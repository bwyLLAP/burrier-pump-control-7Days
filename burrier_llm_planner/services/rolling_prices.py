"""Rolling NSW1 price history and forecast composition for weekly planning."""
from __future__ import annotations

import csv
import io
import logging
import math
import re
import time
import zipfile
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from requests import RequestException

from .aemo_price import NEMWEB_PREDISPATCH_URL, parse_predispatch_zip
from .flowpower_week_ahead import (
    FLOWPOWER_SOURCE, FlowPowerArchive, FlowPowerForecast, FlowPowerForecastService,
)
from .kwatch_prices import KWatchPriceError, KWatchPriceService
from .pd7day_price import PD7DayPriceService, PD7DayPriceWindow
from .weekly_planning import cap_weekly_prices


ZONE_NAME = "Australia/Sydney"
ZONE = ZoneInfo(ZONE_NAME)
NEM_TIMEZONE = "Etc/GMT-10"  # AEMO market timestamps remain UTC+10 (AEST).
DISPATCH_CURRENT_URL = "https://www.nemweb.com.au/Reports/CURRENT/DispatchIS_Reports/"
DISPATCH_ARCHIVE_URL = "https://www.nemweb.com.au/REPORTS/ARCHIVE/DispatchIS_Reports/"
DISPATCH_DASHBOARD_URL = "https://visualisations.aemo.com.au/aemo/apps/api/report/5MIN"
DASHBOARD_CACHE_NAME = "aemo_dashboard_5min_nsw1.csv"
DISPATCH_NAME = re.compile(r"PUBLIC_DISPATCHIS_(\d{12})_\d+\.zip$", re.IGNORECASE)
DISPATCH_ARCHIVE_NAME = re.compile(r"PUBLIC_DISPATCHIS_(\d{8})\.zip$", re.IGNORECASE)
PLANNING_DAY_START_HOUR = 6  # Flow Power publishes at about 05:30 Sydney time.
PLANNING_DAYS = 7  # Includes the planning day itself.
LOGGER = logging.getLogger(__name__)


class RollingPriceError(RuntimeError):
    """Raised when a safe continuous rolling price horizon cannot be built."""


@dataclass(frozen=True)
class VolumeCorrection:
    actual_minus_planned_ml: float
    adjusted_future_target_ml: float


@dataclass(frozen=True)
class RollingPriceWindow:
    frame: pd.DataFrame
    optimisation_frame: pd.DataFrame
    allocation_frame: pd.DataFrame
    default_display_start: pd.Timestamp
    default_display_end: pd.Timestamp
    retrieved_at: pd.Timestamp
    source_names: tuple[str, ...] = ()
    previous_actual_frame: pd.DataFrame | None = None
    previous_forecast: PD7DayPriceWindow | None = None
    original_forecast: PD7DayPriceWindow | None = None
    previous_flowpower: FlowPowerForecast | None = None
    original_flowpower: FlowPowerForecast | None = None
    flowpower_only: bool = False
    plan_end: pd.Timestamp | None = None
    forecast_pending: bool = False


def scheduled_plan_end(now: pd.Timestamp | datetime) -> pd.Timestamp:
    """Midnight after the seventh planning day; a planning day starts at 06:00."""
    current = pd.Timestamp(now)
    current = current.tz_localize(ZONE_NAME) if current.tzinfo is None else current.tz_convert(ZONE_NAME)
    first = current.normalize()
    if current.hour < PLANNING_DAY_START_HOUR:
        first -= pd.DateOffset(days=1)
    return first + pd.DateOffset(days=PLANNING_DAYS)


def complete_plan_end(now: pd.Timestamp | datetime, forecast: pd.DataFrame) -> pd.Timestamp:
    """The scheduled end, or the last midnight the forecast reaches if it is late."""
    last = pd.Timestamp(pd.DatetimeIndex(forecast["DateTime"]).max()).tz_convert(ZONE_NAME)
    covered = (last + pd.Timedelta(minutes=30)).normalize()
    end = min(scheduled_plan_end(now), covered)
    if end <= pd.Timestamp(now):
        raise RollingPriceError("The latest week-ahead forecast has expired. Try again later.")
    return end


def calendar_week_prices(
    price_frame: pd.DataFrame,
    monday: pd.Timestamp | datetime | date,
) -> pd.DataFrame:
    """Extract a complete local Monday-to-Sunday price set for the baseline plan."""
    start = pd.Timestamp(monday)
    start = start.tz_localize(ZONE_NAME) if start.tzinfo is None else start.tz_convert(ZONE_NAME)
    start = start.normalize()
    end = start + pd.DateOffset(days=7)
    expected = pd.date_range(start, end, freq="30min", inclusive="left")
    frame = price_frame.copy()
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame["DateTime"], errors="raise"))
    timestamps = timestamps.tz_localize(ZONE_NAME) if timestamps.tz is None else timestamps.tz_convert(ZONE_NAME)
    frame["DateTime"] = timestamps
    selected = frame[(frame["DateTime"] >= start) & (frame["DateTime"] < end)].copy()
    if selected["DateTime"].duplicated().any():
        raise RollingPriceError("The calendar-week baseline contains duplicate half-hours.")
    selected = selected.set_index("DateTime").reindex(expected)
    if "Price" not in selected or selected["Price"].isna().any():
        missing = int(selected["Price"].isna().sum()) if "Price" in selected else len(expected)
        raise RollingPriceError(
            f"The calendar-week baseline has {missing} missing half-hour prices."
        )
    selected.index.name = "DateTime"
    return selected.reset_index()


def calculate_volume_correction(
    base_future_target_ml: float,
    actual_to_date_ml: float,
    planned_to_date_ml: float,
) -> VolumeCorrection:
    values = np.asarray(
        [base_future_target_ml, actual_to_date_ml, planned_to_date_ml], dtype=float
    )
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Pumping volumes must be finite and non-negative.")
    variance = float(actual_to_date_ml - planned_to_date_ml)
    return VolumeCorrection(
        actual_minus_planned_ml=variance,
        adjusted_future_target_ml=max(0.0, float(base_future_target_ml) - variance),
    )


def _normalise(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["DateTime", "Price", "PriceSource"])
    required = {"DateTime", "Price"}
    if not required.issubset(frame.columns):
        raise RollingPriceError(f"{source} data is missing DateTime or Price.")
    result = frame.loc[:, ["DateTime", "Price"]].copy()
    index = pd.DatetimeIndex(pd.to_datetime(result.pop("DateTime"), errors="raise"))
    index = index.tz_localize(ZONE_NAME) if index.tz is None else index.tz_convert(ZONE_NAME)
    result.insert(0, "DateTime", index)
    result["Price"] = pd.to_numeric(result["Price"], errors="raise")
    if not np.isfinite(result["Price"].to_numpy(float)).all():
        raise RollingPriceError(f"{source} prices must be finite.")
    if result["DateTime"].duplicated().any():
        raise RollingPriceError(f"{source} data contains duplicate half-hours.")
    result["PriceSource"] = source
    if "IsActual" in frame and source == "KWatch actual":
        result.loc[~frame["IsActual"].astype(bool), "PriceSource"] = "KWatch live estimate"
    return result.sort_values("DateTime").reset_index(drop=True)


def compose_rolling_price_window(
    *,
    actual: pd.DataFrame,
    one_day: pd.DataFrame,
    seven_day: pd.DataFrame,
    week_ahead: pd.DataFrame | None = None,
    historical_fallback: pd.DataFrame | None = None,
    actual_source: str = "Actual",
    one_day_source: str = "1-day forecast",
    now: pd.Timestamp | datetime,
    display_monday: pd.Timestamp | datetime,
    plan_end: pd.Timestamp | None = None,
) -> RollingPriceWindow:
    """Join completed actuals, short forecast, and long forecast by priority."""
    current = pd.Timestamp(now)
    current = current.tz_localize(ZONE_NAME) if current.tzinfo is None else current.tz_convert(ZONE_NAME)
    monday = pd.Timestamp(display_monday)
    monday = monday.tz_localize(ZONE_NAME) if monday.tzinfo is None else monday.tz_convert(ZONE_NAME)
    monday = monday.normalize()
    future_start = current.ceil("30min")
    if current == current.floor("30min"):
        future_start = current
    default_end = monday + pd.Timedelta(days=7)
    # Only the current week may end early, while Monday's forecast is awaited.
    required_end = default_end
    if plan_end is not None and monday <= current < default_end:
        required_end = min(default_end, plan_end)
    optimisation_index = pd.date_range(
        future_start, required_end, freq="30min", inclusive="left",
    ) if future_start < required_end else pd.DatetimeIndex([], tz=ZONE_NAME)

    actual_frame = _normalise(actual, actual_source)
    one_day_frame = _normalise(one_day, one_day_source)
    seven_day_frame = _normalise(seven_day, "7-day forecast")
    week_ahead_frame = _normalise(week_ahead, FLOWPOWER_SOURCE)
    fallback_frame = _normalise(
        historical_fallback, "Monday forecast fallback",
    )
    if plan_end is not None:
        # Prices for an incomplete last day are left out of the plan and the chart.
        one_day_frame, seven_day_frame, week_ahead_frame, fallback_frame = (
            item[item["DateTime"] < plan_end]
            for item in (one_day_frame, seven_day_frame, week_ahead_frame, fallback_frame)
        )
    actual_frame = actual_frame[actual_frame["DateTime"] < future_start]
    actual_frame = actual_frame.assign(
        ActualPrice=actual_frame["Price"].where(actual_frame["PriceSource"] == actual_source),
    )
    previous_start = monday - pd.DateOffset(days=7)
    previous_end = min(monday, current.tz_convert("UTC").floor("30min"))
    previous_actual = actual_frame.loc[
        actual_frame["DateTime"].between(previous_start, previous_end, inclusive="left")
        & actual_frame["ActualPrice"].notna(),
        ["DateTime", "Price"],
    ].reset_index(drop=True)
    # Keep the latest short forecast for the unfinished current half-hour as well.
    # Completed actual intervals still win during source-priority deduplication below.
    seven_day_frame = seven_day_frame[seven_day_frame["DateTime"] >= future_start]
    # Elapsed Flow Power intervals only fill gaps where no actual price is available.
    elapsed_week_ahead = week_ahead_frame[week_ahead_frame["DateTime"] < future_start]
    week_ahead_frame = week_ahead_frame[week_ahead_frame["DateTime"] >= future_start]

    # Later concatenated sources win.  This makes the one-day forecast preferred
    # over PD7Day in its valid range, and actuals preferred for elapsed intervals.
    populated = [
        frame for frame in (
            fallback_frame, elapsed_week_ahead, seven_day_frame, week_ahead_frame, one_day_frame, actual_frame,
        ) if not frame.empty
    ]
    combined = pd.concat(populated, ignore_index=True).drop_duplicates("DateTime", keep="last")
    combined = combined[combined["DateTime"] >= min(monday, future_start)].sort_values("DateTime")
    combined = cap_weekly_prices(combined.reset_index(drop=True))

    available_end = (
        combined["DateTime"].max() + pd.Timedelta(minutes=30)
        if not combined.empty else required_end
    )
    display_end = max(required_end, available_end)
    display_index = pd.date_range(
        min(monday, future_start), display_end, freq="30min", inclusive="left",
    )
    combined = combined.set_index("DateTime").reindex(display_index)
    required_index = pd.date_range(
        min(monday, future_start), required_end, freq="30min", inclusive="left",
    )
    required_missing = combined.reindex(required_index)["Price"].isna()
    if required_missing.any():
        examples = ", ".join(
            stamp.strftime("%a %d %b %H:%M") for stamp in required_index[required_missing][:5]
        )
        raise RollingPriceError(
            f"The displayed price window has {int(required_missing.sum())} missing half-hour "
            f"prices; first: {examples}."
        )
    combined.index.name = "DateTime"
    combined = combined.reset_index()

    optimisation = combined[combined["DateTime"].isin(optimisation_index)].copy()
    optimisation = optimisation.set_index("DateTime").reindex(optimisation_index)
    missing = optimisation["Price"].isna()
    if missing.any():
        examples = ", ".join(stamp.strftime("%a %d %b %H:%M") for stamp in optimisation.index[missing][:5])
        raise RollingPriceError(
            f"The future seven-day horizon has {int(missing.sum())} missing half-hour prices; first: {examples}."
        )
    optimisation.index.name = "DateTime"
    optimisation = optimisation.reset_index()

    # Preserve the underlying seven-day forecast separately.  The first-stage
    # optimiser uses it to allocate volume between days before the short-term
    # forecast is allowed to move tomorrow's operating window.
    # Flow Power week-ahead prices replace AEMO PD7Day wherever they exist.
    allocation_sources = [f for f in (seven_day_frame, week_ahead_frame) if not f.empty]
    allocation = (
        pd.concat(allocation_sources, ignore_index=True).drop_duplicates("DateTime", keep="last")
        .sort_values("DateTime").reset_index(drop=True)
        if allocation_sources else seven_day_frame
    )
    allocation = cap_weekly_prices(allocation.copy())
    return RollingPriceWindow(
        frame=combined,
        optimisation_frame=optimisation,
        allocation_frame=allocation,
        default_display_start=monday,
        default_display_end=default_end,
        retrieved_at=pd.Timestamp.now(tz="UTC"),
        previous_actual_frame=previous_actual,
        plan_end=plan_end,
        forecast_pending=plan_end is not None and plan_end < scheduled_plan_end(current),
    )


def _market_interval_starts(values: pd.Series, minutes: int) -> pd.DatetimeIndex:
    ends = pd.DatetimeIndex(pd.to_datetime(values, errors="raise", format="mixed"))
    ends = ends.tz_localize(NEM_TIMEZONE) if ends.tz is None else ends.tz_convert(NEM_TIMEZONE)
    return (ends - pd.Timedelta(minutes=minutes)).tz_convert(ZONE_NAME)


def _parse_dispatch_zip(content: bytes, source_name: str) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise RollingPriceError(f"{source_name} contains no CSV.")
            rows = list(csv.reader(io.StringIO(archive.read(csv_names[0]).decode("utf-8-sig"))))
    except (zipfile.BadZipFile, UnicodeDecodeError) as exc:
        raise RollingPriceError(f"{source_name} is not a valid Dispatch ZIP.") from exc
    header = None
    records: list[dict[str, object]] = []
    for row in rows:
        if row[:4] == ["I", "DISPATCH", "PRICE", "5"]:
            header = row[4:]
        elif header is not None and row[:4] == ["D", "DISPATCH", "PRICE", "5"]:
            record = dict(zip(header, row[4:]))
            if record.get("REGIONID") == "NSW1" and record.get("INTERVENTION") == "0":
                price = float(record["RRP"])
                if not math.isfinite(price):
                    raise RollingPriceError("Dispatch RRP is not finite.")
                records.append({"DateTime": record["SETTLEMENTDATE"], "Price": price})
    if not records:
        raise RollingPriceError(f"{source_name} contains no NSW1 Dispatch price.")
    return pd.DataFrame(records)


def _parse_dispatch_archive(content: bytes, source_name: str) -> pd.DataFrame:
    frames = []
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            for name in archive.namelist():
                if name.lower().endswith(".zip"):
                    frames.append(_parse_dispatch_zip(archive.read(name), name))
    except zipfile.BadZipFile as exc:
        raise RollingPriceError(f"{source_name} is not a valid Dispatch archive.") from exc
    if not frames:
        raise RollingPriceError(f"{source_name} contains no Dispatch reports.")
    return pd.concat(frames, ignore_index=True)


def _dispatch_half_hours(five_minute: pd.DataFrame) -> pd.DataFrame:
    if five_minute.empty:
        return pd.DataFrame(columns=["DateTime", "Price"])
    frame = five_minute.copy()
    starts = _market_interval_starts(frame["DateTime"], 5)
    frame["DateTime"] = starts.floor("30min")
    frame["DispatchStart"] = starts
    frame = frame.drop_duplicates("DispatchStart", keep="last")
    grouped = frame.groupby("DateTime")["Price"].agg(["mean", "count"])
    grouped = grouped[grouped["count"] == 6]
    return grouped.reset_index().rename(columns={"mean": "Price"}).loc[:, ["DateTime", "Price"]]


def _week_flowpower(monday: date, live: FlowPowerForecast | None) -> FlowPowerForecast | None:
    """The Flow Power issue for a week's Original plan: archived, else today's if it is Monday."""
    try:
        return FlowPowerArchive().week_issue(monday)
    except Exception as exc:
        LOGGER.info("The Flow Power forecast for %s is not archived: %s", monday, exc)
    if live is not None and live.issued_at is not None and live.issued_at.date() == monday:
        return live
    return None


class RollingAEMOPriceService:
    """Retrieve the three AEMO sources needed by the rolling weekly dashboard."""

    def __init__(
        self, cache_dir: Path, *, session=None, timeout_seconds: float = 60.0,
        kwatch_api_key: str | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.timeout_seconds = timeout_seconds
        self.kwatch_api_key = str(kwatch_api_key).strip() if kwatch_api_key else None
        if session is None:
            import requests
            session = requests.Session()
        self.session = session

    def _links(self, url: str) -> list[str]:
        from bs4 import BeautifulSoup
        response = self.session.get(url, timeout=self.timeout_seconds)
        response.raise_for_status()
        return [
            str(anchor.get("href"))
            for anchor in BeautifulSoup(response.text, "html.parser").find_all("a", href=True)
        ]

    def _download(self, url: str) -> bytes:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        destination = self.cache_dir / url.rsplit("/", 1)[-1]
        if destination.is_file():
            return destination.read_bytes()
        response = self.session.get(url, timeout=self.timeout_seconds)
        response.raise_for_status()
        content = response.content
        if content[:2] != b"PK":
            raise RollingPriceError(f"AEMO returned an invalid ZIP for {destination.name}.")
        destination.write_bytes(content)
        return content

    def _dashboard_actual_rows(self, now: pd.Timestamp) -> pd.DataFrame:
        """Read the rolling 48-hour actual feed with retry and a recent disk fallback."""
        cache_path = self.cache_dir / DASHBOARD_CACHE_NAME
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self.session.post(
                    DISPATCH_DASHBOARD_URL,
                    json={"timeScale": ["5MIN"]},
                    timeout=min(self.timeout_seconds, 15.0),
                )
                response.raise_for_status()
                records = response.json().get("5MIN", [])
                rows = pd.DataFrame([
                    {"DateTime": row.get("SETTLEMENTDATE"), "Price": row.get("RRP")}
                    for row in records
                    if row.get("REGIONID") == "NSW1" and row.get("PERIODTYPE") == "ACTUAL"
                ])
                if rows.empty or rows[["DateTime", "Price"]].isna().any().any():
                    raise RollingPriceError("AEMO 5MIN returned no complete NSW1 actual prices.")
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                rows.to_csv(cache_path, index=False)
                return rows
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))

        if cache_path.is_file():
            cached = pd.read_csv(cache_path)
            if {"DateTime", "Price"}.issubset(cached.columns) and not cached.empty:
                interval_starts = _market_interval_starts(cached["DateTime"], 5)
                current = pd.Timestamp(now)
                current = current.tz_localize(ZONE_NAME) if current.tzinfo is None else current.tz_convert(ZONE_NAME)
                if current - interval_starts.max() <= pd.Timedelta(minutes=90):
                    return cached.loc[:, ["DateTime", "Price"]]

        raise RollingPriceError(
            f"AEMO 5MIN actual prices failed after 3 attempts and no recent cache is available: {last_error}"
        ) from last_error

    def _actual_prices(self, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
        archive_links = [
            link for link in self._links(DISPATCH_ARCHIVE_URL)
            if DISPATCH_ARCHIVE_NAME.search(link)
        ]
        dated_archives = sorted(
            (datetime.strptime(DISPATCH_ARCHIVE_NAME.search(link).group(1), "%Y%m%d").date(), link)
            for link in archive_links
        )
        # Archive dates follow the market clock, which stays on AEST.
        start = pd.Timestamp(start)
        now = pd.Timestamp(now)
        start = start.tz_localize(ZONE_NAME) if start.tzinfo is None else start
        now = now.tz_localize(ZONE_NAME) if now.tzinfo is None else now
        archive_start = start.tz_convert(NEM_TIMEZONE).date()
        archive_end = now.tz_convert(NEM_TIMEZONE).date()
        frames = []
        for archive_date, link in dated_archives:
            if archive_start <= archive_date <= archive_end:
                frames.append(_parse_dispatch_archive(
                    self._download(urljoin(DISPATCH_ARCHIVE_URL, link)), link.rsplit("/", 1)[-1]
                ))
        try:
            current_rows = self._dashboard_actual_rows(now)
        except RollingPriceError as exc:
            LOGGER.info("AEMO dashboard unavailable, filling gaps from Dispatch reports: %s", exc)
        else:
            if not current_rows.empty:
                frames.append(current_rows)
        rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["DateTime", "Price"])
        return self._complete_actual_half_hours(
            rows.drop_duplicates("DateTime"),
            start=start,
            now=now,
        )

    def _one_day_prices(self) -> tuple[pd.DataFrame, str]:
        links = [link for link in self._links(NEMWEB_PREDISPATCH_URL) if link.lower().endswith(".zip")]
        if not links:
            raise RollingPriceError("AEMO PreDispatch directory contains no ZIP reports.")
        latest = max(links)
        frame = parse_predispatch_zip(self._download(urljoin(NEMWEB_PREDISPATCH_URL, latest)))
        frame["DateTime"] = _market_interval_starts(frame["DateTime"], 30)
        return frame, latest.rsplit("/", 1)[-1]

    @staticmethod
    def _report_half_hour(name: str) -> pd.Timestamp | None:
        match = DISPATCH_NAME.search(Path(name).name)
        if match is None:
            return None
        settlement = pd.Timestamp(
            datetime.strptime(match.group(1), "%Y%m%d%H%M"), tz=NEM_TIMEZONE,
        )
        return (settlement - pd.Timedelta(minutes=5)).tz_convert(ZONE_NAME).floor("30min")

    def _complete_actual_half_hours(
        self,
        five_minute: pd.DataFrame,
        *,
        start: pd.Timestamp,
        now: pd.Timestamp,
    ) -> pd.DataFrame:
        """Backfill archive/dashboard boundary gaps from exact Dispatch reports."""

        start = pd.Timestamp(start)
        start = start.tz_localize(ZONE_NAME) if start.tzinfo is None else start.tz_convert(ZONE_NAME)
        now = pd.Timestamp(now)
        now = now.tz_localize(ZONE_NAME) if now.tzinfo is None else now.tz_convert(ZONE_NAME)
        expected = pd.date_range(
            start.floor("30min"), now.floor("30min"), freq="30min", inclusive="left",
        )

        def missing_intervals(rows: pd.DataFrame) -> tuple[pd.DataFrame, set[pd.Timestamp]]:
            half_hours = _dispatch_half_hours(rows)
            present = set(pd.DatetimeIndex(half_hours["DateTime"]))
            return half_hours, set(expected).difference(present)

        combined = five_minute.copy()
        half_hours, missing = missing_intervals(combined)
        if not missing:
            return half_hours

        cached_paths = [
            path for path in self.cache_dir.glob("PUBLIC_DISPATCHIS_*.zip")
            if self._report_half_hour(path.name) in missing
        ]
        if cached_paths:
            combined = pd.concat([
                combined,
                *(_parse_dispatch_zip(path.read_bytes(), path.name) for path in cached_paths),
            ], ignore_index=True)
            half_hours, missing = missing_intervals(combined)
        if not missing:
            return half_hours

        try:
            links = self._links(DISPATCH_CURRENT_URL)
        except RequestException as exc:
            LOGGER.warning("Current Dispatch directory unavailable: %s", exc)
            # Keep complete half-hours already recovered from the archives or
            # cache. The price composer checks coverage and labels any forecast fill.
            return half_hours
        selected_links = [
            link for link in links if self._report_half_hour(link) in missing
        ]
        current_frames = [combined] if not combined.empty else []
        unavailable = 0
        for link in selected_links:
            try:
                current_frames.append(_parse_dispatch_zip(
                    self._download(urljoin(DISPATCH_CURRENT_URL, link)),
                    link.rsplit("/", 1)[-1],
                ))
            except (RequestException, RollingPriceError):
                unavailable += 1
        if unavailable:
            LOGGER.warning("%d current Dispatch reports were unavailable.", unavailable)
        return _dispatch_half_hours(pd.concat(current_frames, ignore_index=True)) if current_frames else half_hours

    def fetch(
        self, *, now: pd.Timestamp, display_monday: pd.Timestamp,
        strict_kwatch: bool = False,
        use_flowpower_week_ahead: bool = False,
        original_fallback: pd.DataFrame | None = None,
    ) -> RollingPriceWindow:
        def load_actual(fetcher):
            try:
                actual = fetcher(start=display_monday - pd.DateOffset(days=7), now=now)
                if not actual.empty:
                    return actual
            except Exception:
                LOGGER.info("Extended actual price history unavailable. Retrying for the selected week.")
            return fetcher(start=display_monday, now=now)

        try:
            actual = None
            one_day = None
            actual_source = "AEMO actual"
            one_day_source = "AEMO 1-day forecast"
            source_names: list[str] = []
            if self.kwatch_api_key:
                kwatch = KWatchPriceService(
                    self.kwatch_api_key, session=self.session,
                    timeout_seconds=min(self.timeout_seconds, 45.0),
                )
                try:
                    actual = load_actual(kwatch.fetch_actual)
                    actual_source = "KWatch actual"
                    source_names.append(
                        "Flow Power data actual (dispatch30mins + live 5min bridge)"
                        if not actual.empty else "Flow Power data actual unavailable · using Original"
                    )
                except KWatchPriceError as exc:
                    if strict_kwatch:
                        actual = pd.DataFrame(columns=["DateTime", "Price"])
                        source_names.append("Flow Power data actual unavailable · using Original")
                    else:
                        actual = None
                except Exception as exc:
                    if strict_kwatch:
                        actual = pd.DataFrame(columns=["DateTime", "Price"])
                        source_names.append("Flow Power data actual unavailable · using Original")
                    else:
                        actual = None
                try:
                    one_day = kwatch.fetch_predispatch(now=now)
                    one_day_source = "KWatch predispatch"
                except KWatchPriceError as exc:
                    if strict_kwatch:
                        raise RollingPriceError(
                            f"Flow Power data short-term forecast is unavailable. {exc}"
                        ) from exc
                    else:
                        one_day = None
                except Exception as exc:
                    if strict_kwatch:
                        raise RollingPriceError(
                            "Flow Power data short-term forecast is unavailable. "
                            "The rolling price window was not loaded because it must include 1-day prices."
                        ) from exc
                    else:
                        one_day = None
                if strict_kwatch and (one_day is None or one_day.empty):
                    raise RollingPriceError(
                        "Flow Power data short-term forecast is unavailable. "
                        "The rolling price window was not loaded because it must include 1-day prices."
                    )
                if one_day is not None and not one_day.empty:
                    source_names.append("Flow Power data predispatch30mins")
            if actual is None:
                actual = load_actual(self._actual_prices)
                source_names.append("AEMO Dispatch")
            if one_day is None:
                one_day, one_day_name = self._one_day_prices()
                source_names.append(one_day_name)
            monday_date = pd.Timestamp(display_monday).date()
            previous_monday = (pd.Timestamp(display_monday) - pd.DateOffset(days=7)).date()
            empty = pd.DataFrame(columns=["DateTime", "Price"])
            fallback, fallback_source = empty, None
            if original_fallback is not None and not original_fallback.empty:
                fallback = original_fallback.loc[:, ["DateTime", "Price"]].copy()
                fallback_source = "saved Original weekly plan"
            seven_day, week_ahead = empty, None
            extras: dict[str, object] = {}
            # The two modes never share forecasts: Flow Power data stands alone and
            # the AEMO backup uses AEMO forecasts throughout.
            if use_flowpower_week_ahead:
                try:
                    flowpower = FlowPowerForecastService(
                        session=self.session, archive_dir=self.cache_dir.parent / "flowpower_week_ahead",
                    ).fetch()
                except Exception as exc:
                    raise RollingPriceError(
                        f"Flow Power week-ahead forecast is unavailable. {exc} "
                        "Use the AEMO backup or a saved snapshot instead."
                    ) from exc
                week_ahead = flowpower.frame
                source_names.append(flowpower.source_name)
                original_flowpower = _week_flowpower(monday_date, flowpower)
                if fallback_source is None and original_flowpower is not None:
                    fallback = original_flowpower.frame.loc[:, ["DateTime", "Price"]].copy()
                    fallback_source = original_flowpower.source_name
                extras = {
                    "flowpower_only": True, "original_flowpower": original_flowpower,
                    "previous_flowpower": _week_flowpower(previous_monday, None),
                }
            else:
                pd7_service = PD7DayPriceService(session=self.session)
                pd7 = pd7_service.fetch_latest()
                seven_day = pd7.frame.copy()
                seven_day["DateTime"] = _market_interval_starts(seven_day["DateTime"], 30)
                source_names.append(pd7.source_name)

                def aemo_monday(day):
                    try:
                        return pd7_service.fetch_monday(day)
                    except Exception as exc:
                        LOGGER.info("The AEMO forecast for %s is unavailable: %s", day, exc)
                        return None

                if fallback_source is None:
                    monday_window = aemo_monday(monday_date)
                    extras["original_forecast"] = monday_window
                    if monday_window is not None:
                        fallback = monday_window.frame.copy()
                        fallback["DateTime"] = _market_interval_starts(fallback["DateTime"], 30)
                        fallback_source = monday_window.source_name
                extras["previous_forecast"] = aemo_monday(previous_monday)
            window = compose_rolling_price_window(
                actual=actual,
                one_day=one_day,
                seven_day=seven_day,
                week_ahead=week_ahead,
                historical_fallback=fallback,
                actual_source=actual_source,
                one_day_source=one_day_source,
                now=now,
                display_monday=display_monday,
                plan_end=complete_plan_end(now, week_ahead if use_flowpower_week_ahead else seven_day),
            )
            if fallback_source is not None:
                source_names.append(f"Monday fallback: {fallback_source}")
            return replace(window, source_names=tuple(source_names), **extras)
        except RollingPriceError:
            raise
        except Exception as exc:
            raise RollingPriceError(f"Rolling AEMO price retrieval failed: {exc}") from exc
