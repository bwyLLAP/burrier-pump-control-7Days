from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
import html
import hashlib
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from burrier_llm_planner.ui.pump_status import render_pump_status

from burrier_llm_planner.optimization.aemo_weekly import (
    AEMOWeeklyInputs,
    run_aemo_two_stage_rolling_optimization,
    run_aemo_weekly_optimization,
)
from burrier_llm_planner.services.pd7day_price import PD7DayPriceService, PD7DayPriceWindow
from burrier_llm_planner.services.rolling_prices import (
    RollingAEMOPriceService, RollingPriceWindow, VolumeCorrection, calendar_week_prices,
)
from burrier_llm_planner.services.weekly_actuals import (
    ActualPumpRun, ActualRunSummary,
    replacement_dates_for_runs, summarise_actual_runs,
)
from burrier_llm_planner.services.weekly_comparison import (
    DEFAULT_WEEKLY_TARGET_ML, FIXED_DAILY_RUN_HOURS, FixedPumpingComparison, FrozenSchedule, PumpingEstimate,
    build_original_schedule, build_original_schedule_from_prices, compare_fixed_pumping, completed_actual_prices, load_frozen_schedule,
    save_frozen_schedule, schedule_runs_for_day, states_for_runs,
)
from burrier_llm_planner.services.weekly_compensation import (
    CompensationHorizon, RollingTailCapacityError, six_day_base,
    build_rolling_base_definition,
    compensation_day_summaries,
    fixed_states_outside_selected_dates,
    prepare_compensation,
)
from burrier_llm_planner.services.planned_override import (
    constrain_to_planned, shift_runs_to_day, solve_nearest_target, validate_planned_overrides,
)
from burrier_llm_planner.services.weekly_planning import (
    containing_monday, fingerprint, read_snapshot, select_local_week, select_week, snapshot_csv,
)


ZONE = ZoneInfo("Australia/Sydney")
LOGGER = logging.getLogger(__name__)
WEEKLY_FETCH_POLICY_VERSION = 4
WEEKLY_ACTUALS_POLICY_VERSION = 5
ENGLISH_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
ENGLISH_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


@dataclass(frozen=True)
class SixDayContext:
    horizon: CompensationHorizon
    daily_floors: dict[date, int]
    active_history: pd.Series


def _help_icon(help_text: str) -> str:
    """Return a keyboard-focusable inline help icon for compact custom UI."""

    escaped = html.escape(help_text, quote=True)
    return (
        f"<span class='inline-help' title='{escaped}' tabindex='0' "
        f"aria-label='{escaped}'>?</span>"
    )


def _panel_title(label: str, help_text: str, *, subpanel: bool = False) -> None:
    css_class = "subpanel-title" if subpanel else "panel-title"
    st.markdown(
        f"<div class='{css_class} help-label'>"
        f"{html.escape(label)}{_help_icon(help_text)}</div>",
        unsafe_allow_html=True,
    )


def _reference_root() -> Path:
    configured = os.getenv("BURRIER_REFERENCE_DIR")
    return (
        Path(configured) if configured
        else Path(__file__).resolve().parents[1] / "data" / "schedule_references"
    )


def format_english_date(value: date) -> str:
    return (
        f"{ENGLISH_WEEKDAYS[value.weekday()]} {value.day:02d} "
        f"{ENGLISH_MONTHS[value.month - 1]} {value.year}"
    )


def parse_english_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    parts = str(value).split()
    if len(parts) != 4 or parts[2] not in ENGLISH_MONTHS:
        raise ValueError(f"Invalid weekly date: {value}")
    return date(int(parts[3]), ENGLISH_MONTHS.index(parts[2]) + 1, int(parts[1]))


def weekly_fetch_token(monday: date, now: pd.Timestamp | datetime) -> tuple:
    """Invalidate live AEMO prices when the executable half-hour advances."""

    current = _to_local_timestamp(now).floor("30min")
    return monday, current.isoformat(), WEEKLY_FETCH_POLICY_VERSION


def build_weekly_figure(
    frame, result=None, actual_runs=(), default_range=None, baseline_result=None,
    replaced_dates=(), planned_overrides=None,
):
    times = pd.DatetimeIndex(frame["DateTime"])
    display = times.tz_localize(None) if times.tz else times
    working = frame.copy()
    working["DisplayTime"] = display
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=working["DisplayTime"], y=working["Price"], name="Combined price",
        mode="lines", showlegend=False, hoverinfo="skip",
        line=dict(color="#64748B", width=1.5),
    ))
    source_styles = {
        "KWatch actual": ("Actual · Flow Power data", "#172033"),
        "AEMO actual": ("Actual · AEMO", "#172033"),
        "Actual": ("Actual", "#172033"),
        "KWatch live estimate": ("Live price estimate · Flow Power data", "#2563A6"),
        "KWatch predispatch": ("Short-term forecast · Flow Power data", "#2563A6"),
        "Flow Power week-ahead": ("Week-ahead forecast · Flow Power data", "#E8742C"),
        "AEMO 1-day forecast": ("Short-term forecast · AEMO", "#2563A6"),
        "1-day forecast": ("1-day forecast", "#2563A6"),
        "7-day forecast": ("7-day forecast · AEMO", "#7C3AED"),
        "Monday forecast fallback": ("Monday forecast fallback", "#A16207"),
    }
    source_values = (
        working["PriceSource"].dropna().astype(str).drop_duplicates().tolist()
        if "PriceSource" in working.columns else ["Forecast price"]
    )
    for source in source_values:
        label, color = source_styles.get(source, (source, "#64748B"))
        # Blank the other sources' times instead of dropping them, so a line never
        # bridges a gap that another price source covers.
        subset = working if "PriceSource" not in working.columns else working.assign(
            Price=working["Price"].where(working["PriceSource"] == source))
        if subset["Price"].isna().all():
            continue
        figure.add_trace(go.Scatter(
            x=subset["DisplayTime"], y=subset["Price"], name=label, mode="lines",
            line=dict(color=color, width=2), connectgaps=False,
            legend="legend",
            customdata=np.full(len(subset), source, dtype=object),
            hovertemplate=(
                "%{x|%a %d %b %H:%M}<br>Price: %{y:.2f} AUD/MWh"
                "<br>Source: %{customdata}<extra></extra>"
            ),
        ))
    for day in pd.date_range(display[0].normalize(), display[-1].normalize(), freq="D"):
        if day.weekday() < 5:
            figure.add_vrect(
                x0=day + pd.Timedelta(hours=16), x1=day + pd.Timedelta(hours=20),
                fillcolor="rgba(220,65,65,0.20)", line_width=0, layer="below",
            )
    planned_overrides = planned_overrides or {}
    planned_dates = set(planned_overrides)
    override_dates = set(replaced_dates) | replacement_dates_for_runs(actual_runs) | planned_dates

    def add_plan_background(
        plan, fillcolor: str, linecolor: str, excluded_dates: set[date] | None = None,
        line_dash: str = "solid",
    ) -> None:
        if isinstance(plan, FrozenSchedule):
            states = plan.frame["PumpOn"].to_numpy(float) > 0.5
            result_times = pd.DatetimeIndex(plan.frame["DateTime"])
        else:
            states = np.asarray(plan.interval_volume_ml) > 0
            result_times = pd.DatetimeIndex(plan.timestamps)
        if excluded_dates:
            local_times = (
                result_times.tz_localize(ZONE) if result_times.tz is None
                else result_times.tz_convert(ZONE)
            )
            states &= np.asarray([
                timestamp.date() not in excluded_dates for timestamp in local_times
            ])
        result_display = result_times.tz_localize(None) if result_times.tz else result_times
        changes = np.r_[0, np.flatnonzero(states[1:] != states[:-1]) + 1, len(states)]
        for first, stop in zip(changes[:-1], changes[1:]):
            if states[first]:
                end = result_display[stop] if stop < len(result_display) else result_display[-1] + pd.Timedelta(minutes=30)
                figure.add_vrect(
                    x0=result_display[first], x1=end,
                    fillcolor=fillcolor, line_color=linecolor, line_width=1,
                    line_dash=line_dash, layer="below",
                )

    if baseline_result is not None:
        add_plan_background(
            baseline_result, "rgba(176,218,187,0.24)", "rgba(89,151,106,0.55)",
            excluded_dates=override_dates,
        )
    if result is not None:
        add_plan_background(
            result, "rgba(137,207,155,0.42)", "rgba(63,143,84,0.75)",
            line_dash="dash", excluded_dates=planned_dates,
        )
    for runs in planned_overrides.values():
        for run in runs:
            figure.add_vrect(
                x0=pd.Timestamp(run.start).tz_localize(None),
                x1=pd.Timestamp(run.end).tz_localize(None),
                fillcolor="rgba(71,126,170,0.25)", line_color="rgba(71,126,170,0.9)",
                line_width=1, line_dash="dash", layer="below",
            )
    for run in actual_runs:
        figure.add_vrect(
            x0=pd.Timestamp(run.start).tz_localize(None),
            x1=pd.Timestamp(run.end).tz_localize(None),
            fillcolor="rgba(71,126,170,0.25)", line_width=0, layer="below",
        )
    for label, fill, border in [
        ("No pumping · Mon–Fri 16:00–20:00", "rgba(220,65,65,0.20)", "rgba(220,65,65,0)"),
        ("Original weekly plan", "rgba(176,218,187,0.24)", "rgba(89,151,106,0.55)"),
        ("Adjusted rolling plan", "rgba(137,207,155,0.42)", "rgba(63,143,84,0.75)"),
        ("Override", "rgba(71,126,170,0.25)", "rgba(71,126,170,0)"),
        ("Future override", "rgba(71,126,170,0.25)", "rgba(71,126,170,0.9)"),
    ]:
        figure.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=label,
            marker=dict(
                color=fill, symbol="square", size=12,
                line=dict(color=border, width=1 if border else 0),
            ),
            legend="legend2",
        ))
    figure.update_layout(
        height=470, plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=15, r=15, t=125, b=20), hovermode="x unified",
        legend=dict(
            orientation="h", y=1.19, yanchor="bottom", x=0, xanchor="left",
            title=dict(text="Price", side="left"),
        ),
        legend2=dict(
            orientation="h", y=1.07, yanchor="bottom", x=0, xanchor="left",
            title=dict(text="Operating windows", side="left"),
        ),
    )
    chart_range = default_range or [display[0], display[-1] + pd.Timedelta(minutes=30)]
    chart_range = [pd.Timestamp(value).tz_localize(None) if pd.Timestamp(value).tzinfo else value for value in chart_range]
    figure.update_xaxes(
        title="Australia/Sydney local time", dtick=86400000,
        tickformat="%a %d %b", range=chart_range, gridcolor="#E8EDF1",
        rangeslider=dict(visible=True, thickness=0.10), fixedrange=False,
    )
    figure.update_yaxes(title="Price (AUD/MWh)", gridcolor="#E8EDF1")
    return figure


def _result_state_and_volume(result) -> tuple[pd.Series, pd.Series]:
    times = pd.DatetimeIndex(result.timestamps)
    state_values = np.asarray(
        result.pump_on if hasattr(result, "pump_on") else result.interval_volume_ml,
        dtype=float,
    )
    states = state_values > (0.5 if hasattr(result, "pump_on") else 0.0)
    volumes = np.asarray(result.interval_volume_ml, dtype=float)
    return pd.Series(states, index=times), pd.Series(volumes, index=times)


def _format_change_windows(times: pd.DatetimeIndex, states: np.ndarray) -> str:
    states = np.asarray(states, dtype=bool)
    if not states.any():
        return "—"
    changes = np.r_[0, np.flatnonzero(states[1:] != states[:-1]) + 1, len(states)]
    windows = []
    for first, stop in zip(changes[:-1], changes[1:]):
        if not states[first]:
            continue
        end = times[stop] if stop < len(times) else times[-1] + pd.Timedelta(minutes=30)
        windows.append(f"{times[first]:%H:%M}–{end:%H:%M}")
    return ", ".join(windows)


def _schedule_change_rows(before, after, start) -> list[dict[str, object]]:
    """Summarise future operating-window changes between two rolling plans."""
    if before is None or after is None:
        return []
    before_states, before_volume = _result_state_and_volume(before)
    after_states, after_volume = _result_state_and_volume(after)
    index = before_states.index.union(after_states.index).sort_values()
    boundary = _to_local_timestamp(start).ceil("30min")
    index = index[index >= boundary]
    if index.empty:
        return []
    before_states = before_states.reindex(index, fill_value=False).astype(bool)
    after_states = after_states.reindex(index, fill_value=False).astype(bool)
    before_volume = before_volume.reindex(index, fill_value=0.0)
    after_volume = after_volume.reindex(index, fill_value=0.0)
    local_index = index.tz_localize(ZONE) if index.tz is None else index.tz_convert(ZONE)
    rows: list[dict[str, object]] = []
    for day in dict.fromkeys(local_index.date):
        mask = np.asarray(local_index.date) == day
        day_times = local_index[mask]
        old = before_states.to_numpy()[mask]
        new = after_states.to_numpy()[mask]
        if np.array_equal(old, new):
            continue
        removed = old & ~new
        added = new & ~old
        rows.append({
            "Date": f"{ENGLISH_WEEKDAYS[day.weekday()]} {day:%d %b}",
            "Removed windows": _format_change_windows(day_times, removed),
            "Added windows": _format_change_windows(day_times, added),
            "Hours change": float((new.sum() - old.sum()) * 0.5),
            "Volume change (ML)": float(
                after_volume.to_numpy()[mask].sum() - before_volume.to_numpy()[mask].sum()
            ),
        })
    return rows


def _planned_run_rows(result) -> list[dict[str, object]]:
    states = np.asarray(result.interval_volume_ml) > 0
    changes = np.r_[0, np.flatnonzero(states[1:] != states[:-1]) + 1, len(states)]
    rows = []
    for first, stop in zip(changes[:-1], changes[1:]):
        if not states[first]:
            continue
        end = result.timestamps[stop] if stop < len(states) else result.timestamps[-1] + pd.Timedelta(minutes=30)
        rows.append({
            "Type": "Planned", "Start": result.timestamps[first], "End": end,
            "Duration (h)": (stop - first) * 0.5,
            "Volume (ML)": float(result.interval_volume_ml[first:stop].sum()),
            "Cost (AUD)": float(result.interval_cost_aud[first:stop].sum()),
            "Cost basis": "Forecast estimate",
        })
    return rows


def build_run_schedule(result, actual_summary: ActualRunSummary) -> pd.DataFrame:
    actual = actual_summary.rows.copy()
    if not actual.empty:
        actual.insert(0, "Type", "Actual")
    planned = pd.DataFrame(_planned_run_rows(result)) if result is not None else pd.DataFrame()
    populated = [frame for frame in (actual, planned) if not frame.empty]
    combined = pd.concat(populated, ignore_index=True) if populated else pd.DataFrame()
    if combined.empty:
        return pd.DataFrame(columns=[
            "Type", "Start", "End", "Duration (h)", "Volume (ML)", "Cost (AUD)", "Cost basis",
        ])
    return combined.sort_values("Start").reset_index(drop=True)


def display_run_schedule(schedule: pd.DataFrame) -> pd.DataFrame:
    """Expose costs only for completed runs; forecast costs are intentionally omitted."""
    displayed = schedule.copy()
    if displayed.empty:
        return displayed.rename(columns={"Cost (AUD)": "Actual cost (AUD)"})
    planned_mask = displayed["Type"].eq("Planned")
    displayed.loc[planned_mask, "Cost (AUD)"] = np.nan
    displayed.loc[planned_mask, "Cost basis"] = ""
    for column in ("Start", "End"):
        if column in displayed.columns:
            displayed[column] = displayed[column].map(
                lambda value: (
                    value if pd.isna(value)
                    else _to_local_timestamp(value).tz_localize(None)
                )
            )
    return displayed.rename(columns={"Cost (AUD)": "Actual cost (AUD)"})


def _to_local_timestamp(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize(ZONE) if timestamp.tzinfo is None else timestamp.tz_convert(ZONE)


def _boundary_pump_history(
    *, timestamps, pump_on, horizon_start,
    actual_runs: list[ActualPumpRun] | tuple[ActualPumpRun, ...] = (),
    replaced_dates: set[date] | tuple[date, ...] = (),
) -> tuple[bool, int]:
    """Return the pump state immediately before a rolling horizon and its age.

    The frozen plan is the execution assumption when no SCADA record exists.
    An operator override replaces that assumption for its local date.
    """

    index = pd.DatetimeIndex(timestamps)
    index = index.tz_localize(ZONE) if index.tz is None else index.tz_convert(ZONE)
    states = np.rint(np.asarray(pump_on, dtype=float)).astype(int)
    if len(index) != len(states):
        raise ValueError("Boundary history timestamps and pump states must have equal lengths.")
    if not np.isin(states, [0, 1]).all():
        raise ValueError("Boundary pump states must be zero or one.")

    replaced = set(replaced_dates)
    if replaced:
        actual_states = states_for_runs(index, list(actual_runs)).astype(int)
        replacement_mask = np.asarray([stamp.date() in replaced for stamp in index])
        states[replacement_mask] = actual_states[replacement_mask]

    start = _to_local_timestamp(horizon_start)
    previous_time = start - pd.Timedelta(minutes=30)
    positions = np.flatnonzero(index == previous_time)
    if not len(positions):
        # A horizon at the very start of the saved week has no earlier plan
        # interval. Preserve the established safe assumption that the pump has
        # been OFF long enough to start.
        return False, 10_000

    position = int(positions[-1])
    state = int(states[position])
    elapsed = 1
    while position > 0:
        if index[position] - index[position - 1] != pd.Timedelta(minutes=30):
            break
        if int(states[position - 1]) != state:
            break
        elapsed += 1
        position -= 1
    return bool(state), elapsed


def _editor_time(value) -> time:
    if isinstance(value, time):
        return value.replace(tzinfo=None)
    if isinstance(value, datetime):
        return value.time().replace(tzinfo=None)
    try:
        return time.fromisoformat(str(value).strip()).replace(tzinfo=None)
    except ValueError as exc:
        raise ValueError(f"Invalid time value: {value}") from exc


def _runs_from_editor(editor: pd.DataFrame) -> list[ActualPumpRun]:
    runs = []
    for row_number, row in editor.iterrows():
        include = row.get("Include", True)
        if pd.notna(include) and not bool(include):
            continue
        start_date, start_time = row.get("Start date"), row.get("Start time")
        end_date, end_time = row.get("End date"), row.get("End time")
        if pd.isna(start_time) and pd.isna(end_time):
            continue
        values = (start_date, start_time, end_date, end_time)
        if all(pd.isna(value) for value in values):
            continue
        if any(pd.isna(value) for value in values):
            raise ValueError(
                f"Actual run row {row_number + 1} needs a date and time for both start and end."
            )
        start = datetime.combine(parse_english_date(start_date), _editor_time(start_time))
        end = datetime.combine(parse_english_date(end_date), _editor_time(end_time))
        override = row.get("Actual cost override (AUD)")
        runs.append(ActualPumpRun(
            start=_to_local_timestamp(start), end=_to_local_timestamp(end),
            cost_override_aud=None if pd.isna(override) else float(override),
        ))
    return runs


def _actual_editor_frame(runs, default_date: date | None = None) -> pd.DataFrame:
    rows = []
    for run in runs:
        local_start = run.start.tz_convert(ZONE)
        local_end = run.end.tz_convert(ZONE)
        rows.append({
            "Include": True,
            "Start date": format_english_date(local_start.date()),
            "Start time": local_start.time().replace(tzinfo=None),
            "End date": format_english_date(local_end.date()),
            "End time": local_end.time().replace(tzinfo=None),
            "Actual cost override (AUD)": run.cost_override_aud,
        })
    if not rows:
        default_date_label = format_english_date(default_date) if default_date else None
        rows.append({
            "Include": True,
            "Start date": default_date_label,
            "Start time": None,
            "End date": default_date_label,
            "End time": None,
            "Actual cost override (AUD)": None,
        })
    return pd.DataFrame(rows)


def _override_editor_frame(runs: list[ActualPumpRun]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Start": _to_local_timestamp(run.start).time().replace(tzinfo=None),
            "End": _to_local_timestamp(run.end).time().replace(tzinfo=None),
        }
        for run in runs
    ], columns=["Start", "End"])


def _runs_from_override_editor(
    editor: pd.DataFrame,
    selected_day: date,
    *,
    no_pumping: bool,
    daily_cost_override_aud: float | None = None,
    allow_full_day: bool = False,
) -> list[ActualPumpRun]:
    if no_pumping:
        return []
    raw: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for row_number, row in editor.iterrows():
        start_value, end_value = row.get("Start"), row.get("End")
        if pd.isna(start_value) and pd.isna(end_value):
            continue
        if pd.isna(start_value) or pd.isna(end_value):
            raise ValueError(f"Window {row_number + 1} needs both start and end times.")
        start_time = _editor_time(start_value)
        end_time = _editor_time(end_value)
        start = _to_local_timestamp(datetime.combine(selected_day, start_time))
        if end_time == time.min and (start_time != time.min or allow_full_day):
            end = _to_local_timestamp(datetime.combine(selected_day + timedelta(days=1), time.min))
        else:
            end = _to_local_timestamp(datetime.combine(selected_day, end_time))
        if end <= start:
            raise ValueError(f"Window {row_number + 1} end must be after its start.")
        raw.append((start, end))
    total_seconds = sum((end - start).total_seconds() for start, end in raw)
    runs = []
    for start, end in raw:
        override = None
        if daily_cost_override_aud is not None and total_seconds > 0:
            override = float(daily_cost_override_aud) * (
                (end - start).total_seconds() / total_seconds
            )
        runs.append(ActualPumpRun(start=start, end=end, cost_override_aud=override))
    return runs


def _runs_touching_day(runs: list[ActualPumpRun], selected_day: date) -> list[ActualPumpRun]:
    day_start = _to_local_timestamp(datetime.combine(selected_day, time.min))
    day_end = day_start + pd.DateOffset(days=1)
    return [run for run in runs if run.start < day_end and run.end > day_start]


def _replace_day_runs(
    existing: list[ActualPumpRun], selected_day: date, replacements: list[ActualPumpRun],
) -> list[ActualPumpRun]:
    return sorted(
        [run for run in existing if not _runs_touching_day([run], selected_day)] + replacements,
        key=lambda run: run.start,
    )


def _override_summary_rows(
    replaced_dates: set[date], runs: list[ActualPumpRun], flow_lps: float,
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for day in sorted(replaced_dates):
        day_runs = _runs_touching_day(runs, day)
        if not day_runs:
            detail = "No pumping"
            meta = "0.0 h · 0.00 ML"
        else:
            windows = []
            duration_hours = 0.0
            for run in day_runs:
                local_start = _to_local_timestamp(run.start)
                local_end = _to_local_timestamp(run.end)
                windows.append(f"{local_start:%H:%M}–{local_end:%H:%M}")
                duration_hours += (run.end - run.start).total_seconds() / 3600.0
            volume_ml = duration_hours * 3600.0 * flow_lps / 1_000_000.0
            detail = ", ".join(windows)
            cost_basis = (
                "operator cost" if all(run.cost_override_aud is not None for run in day_runs)
                else "price-based cost"
            )
            meta = f"{duration_hours:.1f} h · {volume_ml:.2f} ML · {cost_basis}"
        items.append({
            "day": day,
            "date_label": format_english_date(day),
            "detail": detail,
            "meta": meta,
        })
    return items


def _empty_summary() -> ActualRunSummary:
    return ActualRunSummary(
        rows=pd.DataFrame(columns=[
            "Start", "End", "Duration (h)", "Volume (ML)", "Cost (AUD)", "Cost basis",
        ]), achieved_volume_ml=0.0, actual_cost_aud=0.0,
    )


def _current_week_balance(
    *, target_ml: float, actual_ml: float, replaced_dates: set[date],
    reference_timestamps=None, reference_volumes=None, future_start: pd.Timestamp,
) -> tuple[float, float]:
    """Return remaining weekly target and override variance at the execution boundary."""

    if reference_timestamps is None or reference_volumes is None:
        return max(0.0, float(target_ml)), 0.0
    timestamps = pd.DatetimeIndex(reference_timestamps)
    boundary = pd.Timestamp(future_start)
    if timestamps.tz is not None and boundary.tzinfo is None:
        boundary = boundary.tz_localize(timestamps.tz)
    elif timestamps.tz is None and boundary.tzinfo is not None:
        boundary = boundary.tz_localize(None)
    volumes = np.asarray(reference_volumes, dtype=float)
    elapsed = timestamps < boundary
    replaced = np.asarray([stamp.date() in replaced_dates for stamp in timestamps])
    planned_elapsed = float(volumes[elapsed].sum())
    replaced_planned_elapsed = float(volumes[elapsed & replaced].sum())
    assumed_executed = planned_elapsed - replaced_planned_elapsed + float(actual_ml)
    return (
        max(0.0, float(target_ml) - assumed_executed),
        float(actual_ml) - replaced_planned_elapsed,
    )


def _is_rolling_window(window) -> bool:
    """Support both current and Streamlit-hot-reloaded rolling window instances."""
    return all(hasattr(window, name) for name in (
        "frame", "optimisation_frame", "default_display_start", "default_display_end",
    ))


def _run_bounded_rolling_plan(
    *, horizon, common_params: dict, interval_volume_ml: float,
    target_steps: int, fixed_pump_on: np.ndarray,
    minimum_steps_by_date: dict[date, int],
    maximum_steps_by_date: dict[date, int] | None = None,
    initial_pump_on: bool = False,
    elapsed_state_steps: int = 8,
):
    """Optimise one rolling target while respecting fixed intervals and daily bounds."""

    parameters = {
        **common_params,
        "minimum_daily_run_hours": 0.0,
        "weekly_target_ml": int(target_steps) * interval_volume_ml,
        "minimum_daily_run_steps_by_date": minimum_steps_by_date,
        "maximum_daily_run_steps_by_date": maximum_steps_by_date or {},
        "initial_pump_on": bool(initial_pump_on),
        "elapsed_state_steps": int(elapsed_state_steps),
        "prorate_partial_days": True,
    }
    allocation_inputs = AEMOWeeklyInputs(
        timestamps=horizon.timestamps,
        price_aud_per_mwh=horizon.allocation_prices,
        fixed_pump_on=np.asarray(fixed_pump_on, dtype=float),
        optimisation_start_index=0,
        **parameters,
    )
    return run_aemo_two_stage_rolling_optimization(
        allocation_inputs, horizon.operating_prices,
    )


def _run_with_planned_overrides(
    *, planned: dict[date, list[ActualPumpRun]], flexible_dates: set[date] = frozenset(),
    daily_floor_steps: int = 0, **plan,
):
    """Run one rolling stage with the operator's future dates locked."""
    if not planned:
        return _run_bounded_rolling_plan(**plan)
    limits = constrain_to_planned(
        timestamps=plan["horizon"].timestamps, fixed_pump_on=plan["fixed_pump_on"],
        target_steps=plan["target_steps"], minimum_steps_by_date=plan["minimum_steps_by_date"],
        maximum_steps_by_date=plan.get("maximum_steps_by_date"), planned=planned,
        flexible_dates=flexible_dates, daily_floor_steps=daily_floor_steps,
    )
    plan.update(
        fixed_pump_on=limits.fixed_pump_on, minimum_steps_by_date=limits.minimum_steps_by_date,
        maximum_steps_by_date=limits.maximum_steps_by_date,
    )
    return solve_nearest_target(
        lambda steps: _run_bounded_rolling_plan(**{**plan, "target_steps": steps}), limits.target_steps,
    )


def _stage_replan(planned: dict[date, list[ActualPumpRun]]) -> None:
    """Save future overrides and rebuild the plan on the next run."""
    state = st.session_state
    if state.get("weekly_result") is not None or not state.get("weekly_reoptimisation_pending", False):
        state.weekly_pre_override_result = state.get("weekly_result")
        state.weekly_schedule_change_reference_available = state.get("weekly_result") is not None
    state.weekly_planned_overrides = planned
    state.weekly_reoptimisation_pending = True
    state.weekly_auto_optimise = True
    for key in ("weekly_result", "weekly_schedule_changes", "weekly_schedule_changes_at"):
        state.pop(key, None)
    state.weekly_planned_editor_version = state.get("weekly_planned_editor_version", 0) + 1


def _render_future_overrides(
    *, planned: dict[date, list[ActualPumpRun]], available_dates: list[date], result, frozen,
    flow_lps: float, minimum_run_hours: float, minimum_stop_hours: float, ready: bool,
) -> None:
    """Let the operator fix pumping on future dates; the other dates are replanned."""
    _panel_title(
        "Future dates",
        "Fix the pumping times on one or more future dates. The app keeps those times and replans the other "
        "dates to stay on the weekly target.", subpanel=True,
    )
    version = st.session_state.get("weekly_planned_editor_version", 0)
    chosen = st.multiselect(
        "Future dates to override", options=available_dates, format_func=format_english_date,
        key=f"weekly_planned_dates_{version}", placeholder="Choose one or more dates",
        help="Dates with a full day of forecast prices. The same times apply to every date chosen.",
    )
    if chosen:
        first = min(chosen)
        if first in planned:
            draft = planned[first]
        elif result is not None:
            draft = schedule_runs_for_day(SimpleNamespace(frame=pd.DataFrame(
                {"DateTime": result.timestamps, "PumpOn": result.pump_on})), first)
        else:
            draft = schedule_runs_for_day(frozen, first) if frozen is not None else []
        st.caption(f"Times start from the current plan for {format_english_date(first)}.")
        no_pumping = st.checkbox(
            "No pumping on these dates", key=f"weekly_planned_zero_{first}_{version}",
            value=first in planned and not planned[first],
        )
        editor = st.data_editor(
            _override_editor_frame(draft), num_rows="dynamic", hide_index=True, width="stretch",
            disabled=no_pumping, key=f"weekly_planned_editor_{first}_{version}",
            column_config={
                "Start": st.column_config.TimeColumn("Start", format="HH:mm", step=1800),
                "End": st.column_config.TimeColumn("End", format="HH:mm", step=1800),
            },
        )
    if st.button(
        "Apply and replan", type="primary", width="stretch", disabled=not (chosen and ready),
        key="weekly_apply_planned", help="Locks these dates and replans the other dates straight away.",
    ):
        try:
            runs = _runs_from_override_editor(
                editor, first, no_pumping=no_pumping, allow_full_day=True,
            )
            if not runs and not no_pumping:
                raise ValueError("Enter at least one window, or select No pumping on these dates.")
            updated = {**planned, **{day: shift_runs_to_day(runs, day) for day in chosen}}
            validate_planned_overrides(
                updated, minimum_run_hours=minimum_run_hours, minimum_stop_hours=minimum_stop_hours,
            )
            _stage_replan(updated)
            st.rerun()
        except ValueError as exc:
            st.error(f"Future override not applied: {exc}")
    for item in _override_summary_rows(set(planned), [run for runs in planned.values() for run in runs], flow_lps):
        with st.container(border=True):
            summary, remove = st.columns([6, 1], vertical_alignment="center")
            summary.markdown(f"**{item['date_label']}** · Future")
            summary.caption(f"{item['detail']} · {item['meta'].replace(' · price-based cost', '')}")
            if remove.button(
                "×", key=f"weekly_remove_planned_{item['day']}", width="stretch",
                help=f"Cancel the future override for {item['date_label']} and replan",
            ):
                _stage_replan({day: runs for day, runs in planned.items() if day != item["day"]})
                st.rerun()


def _weekly_fingerprint(window, monday: date, parameters: dict) -> str:
    if _is_rolling_window(window):
        canonical = window.optimisation_frame.loc[:, ["DateTime", "Price", "PriceSource"]].to_csv(
            index=False, date_format="%Y-%m-%dT%H:%M:%S%z"
        )
        allocation_frame = getattr(window, "allocation_frame", None)
        if allocation_frame is not None:
            canonical += allocation_frame.loc[:, ["DateTime", "Price", "PriceSource"]].to_csv(
                index=False, date_format="%Y-%m-%dT%H:%M:%S%z"
            )
        return hashlib.sha256(
            canonical.encode("utf-8") + str((monday, parameters)).encode("utf-8")
        ).hexdigest()
    return fingerprint(window, monday, parameters)


def actual_editor_week_limits(monday: date) -> tuple[datetime, datetime]:
    """Return local, naive editor bounds covering only the selected calendar week."""
    week_start = datetime.combine(monday, time.min)
    week_end = datetime.combine(monday + timedelta(days=6), time.max).replace(microsecond=0)
    return week_start, week_end


def _create_frozen_reference(
    *, monday: date, target: float, common_params: dict[str, float], window,
) -> FrozenSchedule:
    flowpower = getattr(window, "original_flowpower", None)
    if flowpower is not None:
        schedule = build_original_schedule_from_prices(
            monday=monday, frame=select_local_week(flowpower.frame, monday),
            issued_at=flowpower.issued_at, source_name=flowpower.source_name,
            target_ml=target, pump_settings=common_params,
        )
        save_frozen_schedule(_reference_root(), schedule)
        return schedule
    if not _is_rolling_window(window) and hasattr(window, "run_datetime"):
        reference_window = window
    elif getattr(window, "original_forecast", None) is not None:
        reference_window = window.original_forecast
    else:
        reference_window = PD7DayPriceService().fetch_monday(monday)
    schedule = build_original_schedule(
        monday=monday, forecast=reference_window, target_ml=target, pump_settings=common_params,
    )
    save_frozen_schedule(_reference_root(), schedule)
    return schedule


def _money(cost: float) -> str:
    sign = "-" if round(cost, 2) < 0 else ""
    return f"{sign}${abs(cost):,.2f}"


def _comparison_track(
    label: str, plan: PumpingEstimate | None, slots: pd.DatetimeIndex,
    coverage_end: pd.Timestamp | None = None,
) -> str:
    cells = []
    interval = pd.Timedelta(minutes=30)
    for start in slots:
        end = start + interval
        clock = f"{start:%H:%M}–{end:%H:%M}"
        if coverage_end is not None and start >= coverage_end:
            cells.append(
                f"<span style='background:#f1f5f6' title='{clock} · Outside rolling schedule'></span>"
            )
            continue
        shade = "#e3eaec"
        segments = []
        if plan is not None:
            fill = []
            for left, right in plan.runs:
                left, right = max(start, left), min(end, right)
                if left < right:
                    segments.append(f"{left:%H:%M:%S}–{right:%H:%M:%S}")
                    left_percent = f"{100 * (left - start) / interval:.3f}%"
                    right_percent = f"{100 * (right - start) / interval:.3f}%"
                    fill.extend((
                        f"{shade} {left_percent}", f"var(--teal) {left_percent} {right_percent}",
                        f"{shade} {right_percent}",
                    ))
            if fill:
                shade = f"linear-gradient(to right,{','.join(fill)})"
        state = (
            "Schedule unavailable" if plan is None else
            f"Pump ON {', '.join(segments)}" if segments else "Pump OFF"
        )
        cells.append(f"<span style='background:{shade}' title='{clock} · {state}'></span>")
    return (
        f"<div class='window-line'><em>{label}</em>"
        f"<div class='window-track' style='--slots:{len(slots)}'>{''.join(cells)}</div></div>"
    )


def _comparison_stats(day: FixedPumpingComparison, *, show_cost: bool) -> str:
    app, fixed = day.app, day.fixed
    if app is None:
        return "<div class='review-stats'>App schedule unavailable for this date.</div>"
    stats = []
    priced = show_cost and app.cost_aud is not None and fixed.cost_aud is not None
    if priced:
        delta = app.cost_aud - fixed.cost_aud
        stats.append(
            f"Cost <b>{_money(app.cost_aud)}</b> vs <b>{_money(fixed.cost_aud)}</b> · Change <b>"
            f"{'+' if round(delta, 2) > 0 else ''}{_money(delta)}</b>"
        )
    elif show_cost:
        stats.append("Cost unavailable · actual prices incomplete")
    stats.extend((
        f"Hours <b>{app.hours:.1f} h</b> vs <b>{fixed.hours:.1f} h</b> · Change <b>{app.hours - fixed.hours:+.1f} h</b>",
        f"Volume <b>{app.volume_ml:.2f} ML</b> vs <b>{fixed.volume_ml:.2f} ML</b> · Change <b>{app.volume_ml - fixed.volume_ml:+.2f} ML</b>",
    ))
    if priced and app.volume_ml > 0 and fixed.volume_ml > 0:
        first = app.cost_aud / app.volume_ml
        second = fixed.cost_aud / fixed.volume_ml
        change = first - second
        stats.append(
            f"Pumping cost per ML <b>{_money(first)}/ML</b> vs <b>{_money(second)}/ML</b> · Change <b>"
            f"{'+' if round(change, 2) > 0 else ''}{_money(change)}/ML</b>"
        )
    return "<div class='review-stats'>" + "".join(f"<span>{stat}</span>" for stat in stats) + "</div>"


def _render_cost_saving(
    label: str, monday: date, elapsed: list[FixedPumpingComparison], cutoff: pd.Timestamp,
) -> None:
    start = pd.Timestamp(monday, tz=ZONE)
    if not elapsed:
        st.markdown(f"**{label}** · No completed intervals")
    elif any(day.app is None or day.app.cost_aud is None or day.fixed.cost_aud is None for day in elapsed):
        st.markdown(f"**{label}** · Unavailable")
        st.caption("Both schedules and actual prices for their elapsed pumping intervals are required.")
    else:
        fixed_cost = sum(day.fixed.cost_aud for day in elapsed)
        app_cost = sum(day.app.cost_aud for day in elapsed)
        st.markdown(f"**{label}** · **{_money(fixed_cost - app_cost)}**")
        fixed_volume = sum(day.fixed.volume_ml for day in elapsed)
        app_volume = sum(day.app.volume_ml for day in elapsed)
        st.caption(
            f"{start:%a %d %b %H:%M} to {cutoff:%a %d %b %H:%M} Sydney · Actual prices · "
            f"App {app_volume:.2f} ML vs fixed {fixed_volume:.2f} ML"
        )


def _render_fixed_pumping_comparison(
    days: list[FixedPumpingComparison], cutoff: pd.Timestamp, today: date,
) -> None:
    cards = []
    for day in days:
        day_start = pd.Timestamp(day.day, tz=ZONE)
        day_end = pd.Timestamp(day.day + timedelta(days=1), tz=ZONE)
        slots = pd.date_range(day_start, day_end, freq="30min", inclusive="left")
        tomorrow = day.day == today + timedelta(days=1)
        date_label = format_english_date(day.day)
        if tomorrow:
            date_label += " · Tomorrow"
        if day.coverage_end is not None:
            date_label += f" · Rolling plan to {day.coverage_end:%H:%M}"
        match = None
        if day.app is not None:
            overlap = sum(
                max(0.0, (min(app_end, fixed_end) - max(app_start, fixed_start)).total_seconds()) / 3600
                for app_start, app_end in day.app.runs
                for fixed_start, fixed_end in day.fixed.runs
            )
            union = day.app.hours + day.fixed.hours - overlap
            match = min(100.0, 100 * overlap / union) if union else None
        description = "Share of pumping time common to both schedules"
        percentage = f"{match:.0f}%" if match is not None else "—"
        cards.append(
            f"<section class='day-review{' tomorrow' if tomorrow else ''}'>"
            f"<div class='match-ring{' empty' if match is None else ''}' "
            f"style='--match:{match or 0:.2f}%' title='{description}'>"
            f"<span>{percentage}</span><small>MATCH</small></div>"
            f"<div class='day-review-body'><div class='day-review-head'>"
            f"<strong>{date_label}</strong></div>"
            + _comparison_track("App schedule", day.app, slots, day.coverage_end)
            + _comparison_track("Fixed 32 ML/day", day.fixed, slots, day.coverage_end)
            + _comparison_stats(day, show_cost=(day.coverage_end or day_end) <= cutoff)
            + "</div></section>"
        )
    st.markdown("".join(cards), unsafe_allow_html=True)


LAST_WEEK_MODE = "Flexible"


def _flexible(pump_settings: dict) -> dict:
    """Last week is always rebuilt in Flexible mode: no daily minimum run."""
    return {**pump_settings, "minimum_daily_run_hours": 0.0}


def _last_week_target(pump_settings: dict) -> float:
    return FIXED_DAILY_RUN_HOURS * 7 * 3600 * pump_settings["flow_lps"] / 1_000_000


@st.cache_data(show_spinner=False, max_entries=16)
def _rebuild_last_week_schedule(
    monday: date, forecast: PD7DayPriceWindow, pump_settings: dict,
) -> FrozenSchedule:
    return build_original_schedule(
        monday=monday, forecast=forecast, target_ml=_last_week_target(pump_settings),
        pump_settings=pump_settings,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _rebuild_last_week_from_flowpower(
    monday: date, frame: pd.DataFrame, issued_at: pd.Timestamp, source_name: str, pump_settings: dict,
) -> FrozenSchedule:
    return build_original_schedule_from_prices(
        monday=monday, frame=select_local_week(frame, monday), issued_at=issued_at,
        source_name=source_name, target_ml=_last_week_target(pump_settings), pump_settings=pump_settings,
    )


def _render_last_week_comparison(
    *, monday: date, cutoff: pd.Timestamp, today: date, price_window: RollingPriceWindow | None,
    pump_settings: dict,
) -> None:
    end = pd.Timestamp(monday, tz=ZONE)
    previous_monday = monday - timedelta(days=7)
    label = "Full-week cost saving"
    if cutoff < end:
        st.markdown(f"**{label}** · Week still in progress")
        return
    if price_window is None:
        st.markdown(f"**{label}** · Unavailable")
        st.caption("Load live prices to retrieve last week's original forecast.")
        return
    settings = _flexible(pump_settings)
    flowpower = getattr(price_window, "previous_flowpower", None)
    aemo = getattr(price_window, "previous_forecast", None)
    original, note, problems = None, "", []
    if flowpower is not None:
        try:
            original = _rebuild_last_week_from_flowpower(
                previous_monday, flowpower.frame, flowpower.issued_at, flowpower.source_name, settings,
            )
            note = f"Rebuilt from the Flow Power week-ahead forecast issued {original.issued_at:%a %d %b %H:%M} Sydney."
        except (RuntimeError, ValueError) as exc:
            LOGGER.warning("Last week's Flow Power rebuild failed: %s", exc)
            problems.append(f"Flow Power forecast: {exc}")
    if original is None and aemo is not None:
        try:
            original = _rebuild_last_week_schedule(previous_monday, aemo, settings)
            note = (
                f"Rebuilt from the AEMO forecast issued {original.issued_at:%a %d %b %H:%M} Sydney"
                + (" because last week's Flow Power forecast was not archived." if flowpower is None else ".")
            )
        except (RuntimeError, ValueError) as exc:
            LOGGER.warning("Last week's AEMO rebuild failed: %s", exc)
            problems.append(f"AEMO forecast: {exc}")
    if original is None:
        st.markdown(f"**{label}** · Unavailable")
        st.caption(
            "Last week's original forecast is unavailable from the Flow Power archive and AEMO. "
            + " ".join(problems)
        )
        return
    actuals = price_window.previous_actual_frame
    if actuals is None:
        actuals = pd.DataFrame(columns=["DateTime", "Price"])
    try:
        comparison = compare_fixed_pumping(
            monday=previous_monday, display_frame=actuals, original=original, end_at=end,
            flow_lps=settings["flow_lps"], power_kw=settings["max_power_kw"],
        )
    except (RuntimeError, ValueError) as exc:
        LOGGER.warning("Last week's comparison unavailable: %s", exc)
        st.markdown(f"**{label}** · Unavailable")
        st.caption(f"Could not compare last week's schedule with fixed pumping. {exc}")
        return
    _render_cost_saving(label, previous_monday, comparison, end)
    st.caption(
        f"{note} Both plans target {original.weekly_target_ml:.2f} ML. The App plan uses "
        f"{LAST_WEEK_MODE} mode (no daily minimum) and the current pump settings."
    )
    _render_fixed_pumping_comparison(comparison, cutoff, today)


def _render_week_comparison(
    *, monday: date, now: pd.Timestamp, display_frame, price_window, frozen, result,
    saved_runs, saved_replaced_dates, pump_settings: dict,
) -> None:
    with st.container(border=True, key="cost_module"):
        st.subheader("04 · Cost comparison")
        _panel_title(
            "Daily window comparison",
            "The fixed plan runs 07:00–15:30 Sydney time each day and pumps 32.13 ML at 1,050 L/s. "
            "Cost savings use actual electricity prices "
            "for completed intervals. The app assumes the planned runs on dates without an override.",
        )
        actual_prices, cutoff = completed_actual_prices(display_frame, now)
        next_monday = monday + timedelta(days=7)
        with st.expander("Last week", expanded=False):
            _render_last_week_comparison(
                monday=monday, cutoff=cutoff, today=now.date(), price_window=price_window,
                pump_settings=pump_settings,
            )

        st.markdown("**This week**")
        next_days = []
        if frozen is None and result is None:
            st.info("Optimise the weekly plan to compare it with fixed pumping.")
        else:
            try:
                inputs = dict(
                    monday=monday, display_frame=actual_prices, original=frozen,
                    rolling=result, actual_runs=saved_runs, replaced_dates=saved_replaced_dates,
                    flow_lps=pump_settings["flow_lps"], power_kw=pump_settings["max_power_kw"],
                )
                comparison = compare_fixed_pumping(**inputs)
                elapsed_end = min(cutoff, pd.Timestamp(next_monday, tz=ZONE))
                elapsed = compare_fixed_pumping(**inputs, end_at=elapsed_end)
            except ValueError as exc:
                st.info(str(exc))
            else:
                current_days = [day for day in comparison if day.day < next_monday]
                next_days = [
                    day for day in comparison
                    if next_monday <= day.day < next_monday + timedelta(days=7)
                ]
                _render_cost_saving("Week-to-date cost saving", monday, elapsed, elapsed_end)
                _render_fixed_pumping_comparison(current_days, cutoff, now.date())

        with st.expander("Next week", expanded=False):
            if next_days:
                _render_fixed_pumping_comparison(next_days, cutoff, now.date())
            else:
                st.caption("The rolling schedule has no dates in next week.")


def render_weekly_workspace():
    now = pd.Timestamp(datetime.now(ZONE))
    settings_column, input_column, pump_column = st.columns([1, 1, 2], gap="small")
    settings_panel = settings_column.container(border=True, key="pump_settings_module")
    source_panel = input_column.container(border=True, key="price_module")
    pump_panel = pump_column.container()
    with source_panel:
        st.subheader("01 · Electricity prices")
        selected_date = st.date_input(
            "Select any date in the week", now.date(), key="weekly_date",
            help="Select the Monday-to-Sunday week to display.",
        )
    monday = containing_monday(selected_date)
    plan_panel = st.container(border=True, key="plan_module")
    plan_panel.subheader("02 · Weekly pumping plan")
    with settings_panel:
        st.subheader("Pump settings")
        target = st.number_input(
            "Weekly pumping target (ML)", min_value=0.0, value=DEFAULT_WEEKLY_TARGET_ML, step=1.0,
            key="weekly_target", help="At 1,050 L/s the fixed schedule delivers 224.91 ML per week.",
        )
        with st.expander("Operating limits and equipment"):
            planning_mode = st.radio(
                "Planning mode", options=("Balanced", "Flexible"), horizontal=True,
                key="weekly_planning_mode",
                help=(
                    "Balanced keeps the entered minimum run time on each day. Flexible allows the optimiser "
                    "to move pumping between days and does not enforce a daily minimum."
                ),
            )
            flow = st.number_input(
                "Flow (L/s)", min_value=1.0, value=AEMOWeeklyInputs.flow_lps, key="weekly_flow",
                help="Water delivered by the pump each second. This converts run time into pumped volume.",
            )
            power = st.number_input(
                "Pump (kW)", min_value=1.0, value=1950.0, key="weekly_power",
                help="Electrical demand while the pump is running. This is used to estimate pumping cost.",
            )
            standby = st.number_input(
                "Standby (kW)", min_value=0.0, value=12.0, key="weekly_standby",
                help="Electrical demand while the pump is available but not pumping.",
            )
            min_run = st.number_input(
                "Minimum run time (h)", min_value=0.0, max_value=20.0,
                value=4.0, step=0.5, key="weekly_min_run",
                help="Once started, the pump must remain on for at least this many continuous hours.",
            )
            min_stop = st.number_input(
                "Minimum continuous stop time (h)", min_value=0.0, max_value=24.0,
                value=2.0, step=0.5, key="weekly_min_stop",
                help="Once stopped, the pump must remain off for at least this many continuous hours.",
            )
            min_daily_setting = st.number_input(
                "Minimum daily run (h)", min_value=0.0, max_value=20.0,
                value=6.0, step=0.5, key="weekly_min_daily",
                disabled=planning_mode == "Flexible",
                help=(
                    "Minimum pump run time required on each day in Balanced mode. This setting is ignored "
                    "in Flexible mode."
                ),
            )
            min_daily = min_daily_setting if planning_mode == "Balanced" else 0.0
        st.caption(
            f"{planning_mode} · run ≥ {min_run:g} h · stop ≥ {min_stop:g} h · "
            + (f"daily minimum {min_daily:g} h · " if planning_mode == "Balanced" else "no daily minimum · ")
            + "weekdays 16:00–20:00 blocked."
        )

    actuals_token = (monday, WEEKLY_ACTUALS_POLICY_VERSION)
    if st.session_state.get("weekly_actuals_token") != actuals_token:
        st.session_state.weekly_actual_monday = monday
        st.session_state.weekly_actuals_token = actuals_token
        st.session_state.weekly_actual_runs = []
        st.session_state.weekly_actuals_applied = False
        st.session_state.weekly_actual_replaced_dates = []
        st.session_state.weekly_planned_overrides = {}
        st.session_state.pop("weekly_auto_optimise", None)
        for key in (
            "weekly_reference_result", "weekly_baseline_result",
            "weekly_baseline_fingerprint", "weekly_pre_override_result",
            "weekly_schedule_changes", "weekly_schedule_changes_at",
            "weekly_schedule_change_reference_available",
            "weekly_reoptimisation_pending",
            "weekly_current_week_result", "weekly_rolling_base_result",
            "weekly_rolling_base_definition",
        ):
            st.session_state.pop(key, None)
        st.session_state.weekly_actual_editor_version = st.session_state.get("weekly_actual_editor_version", 0) + 1

    if st.session_state.get("weekly_price_week") != monday:
        for key in (
            "weekly_window", "weekly_result", "weekly_result_fingerprint",
            "weekly_load_error", "weekly_pre_override_result",
            "weekly_schedule_changes", "weekly_schedule_changes_at",
            "weekly_schedule_change_reference_available",
            "weekly_reoptimisation_pending",
            "weekly_current_week_result", "weekly_rolling_base_result",
            "weekly_rolling_base_definition",
        ):
            st.session_state.pop(key, None)
        st.session_state.weekly_price_week = monday
        st.session_state.pop("weekly_price_mode", None)

    frozen = load_frozen_schedule(_reference_root(), monday)
    fetch_token = weekly_fetch_token(monday, now)
    with source_panel:
        kwatch_key = st.text_input(
            "Flow Power data API key", type="password", key="weekly_kwatch_key",
            help="Kept only in this Streamlit session; it is not written to a file.",
        )
        kwatch_action, aemo_action = st.columns(2, gap="small")
        load_kwatch = kwatch_action.button(
            "Load Flow Power data", type="primary", width="stretch",
            disabled=not kwatch_key.strip(), key="weekly_load_kwatch",
            help=(
                "Loads Flow Power actual and short-term prices and the Flow Power week-ahead forecast. "
                "AEMO PD7Day only fills times beyond the Flow Power forecast."
            ),
        )
        load_aemo = aemo_action.button(
            "Use AEMO backup", type="secondary", width="stretch",
            key="weekly_load_aemo",
            help="Use only when Flow Power data is unavailable. Loads public AEMO prices.",
        )
        if load_kwatch or load_aemo:
            st.session_state.pop("weekly_reference_attempt", None)
            for key in (
                "weekly_result", "weekly_result_fingerprint",
                "weekly_current_week_result", "weekly_rolling_base_result",
                "weekly_rolling_base_definition",
            ):
                st.session_state.pop(key, None)
            st.session_state.pop("weekly_schedule_changes", None)
            st.session_state.pop("weekly_schedule_changes_at", None)
            selected_key = kwatch_key.strip() if load_kwatch else None
            mode = "Flow Power data" if load_kwatch else "AEMO backup"
            try:
                with st.spinner(f"Loading {mode}…"):
                    st.session_state.weekly_window = RollingAEMOPriceService(
                        Path(__file__).resolve().parents[1] / "data" / "aemo_live_cache",
                        kwatch_api_key=selected_key,
                    ).fetch(
                        now=now,
                        display_monday=pd.Timestamp(monday, tz=ZONE),
                        strict_kwatch=load_kwatch,
                        use_flowpower_week_ahead=load_kwatch,
                        original_fallback=(
                            frozen.frame.loc[:, ["DateTime", "Price"]]
                            if frozen is not None else None
                        ),
                    )
                st.session_state.weekly_price_mode = mode
                st.session_state.pop("weekly_load_error", None)
            except Exception as exc:
                st.session_state.pop("weekly_window", None)
                st.session_state.weekly_load_error = str(exc)

        window = st.session_state.get("weekly_window")
        if window is not None:
            if _is_rolling_window(window):
                mode = st.session_state.get("weekly_price_mode", "Loaded price data")
                st.markdown(
                    f"<div class='compact-price-status'>Ready · {html.escape(mode)}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div class='compact-price-status'>Ready · saved forecast</div>",
                    unsafe_allow_html=True,
                )
        elif st.session_state.get("weekly_load_error"):
            load_error = str(st.session_state.weekly_load_error)
            LOGGER.warning("Weekly price retrieval failed: %s", load_error)
            st.warning(f"Price retrieval failed: {load_error}")
        else:
            st.info("Enter the Flow Power data API key and load prices. Use the AEMO backup only if Flow Power is unavailable.")
        with st.expander("Price details and saved files"):
            st.caption(
                "Flow Power data supplies actual, short-term and week-ahead prices; AEMO PD7Day only fills "
                "times beyond the Flow Power week-ahead forecast. "
                "The AEMO backup uses public AEMO sources for the complete window."
            )
            if frozen is not None:
                st.caption(f"Original weekly plan built from: {frozen.source_name}")
            if window is not None:
                if _is_rolling_window(window):
                    st.caption(" · ".join(window.source_names))
                    st.download_button(
                        "Download price window", window.frame.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"burrier_price_window_{monday}.csv", mime="text/csv",
                        help="Downloads the actual and forecast prices currently shown by the dashboard.",
                    )
                else:
                    st.caption(f"Issued {window.run_datetime} AEST · {window.source_name}")
                    st.download_button(
                        "Download forecast snapshot", snapshot_csv(window),
                        file_name=f"burrier_forecast_{monday}.csv", mime="text/csv",
                        help="Downloads the loaded forecast prices for reuse offline.",
                    )
            upload = st.file_uploader(
                "Saved PD7Day ZIP or snapshot CSV", type=["zip", "csv"], key="weekly_upload",
                help="Loads a previously saved AEMO PD7Day ZIP or dashboard price snapshot instead of retrieving live data.",
            )
            st.caption("Use this fallback when live retrieval is unavailable.")

    if upload is not None:
        upload_id = hashlib.sha256(upload.getvalue()).hexdigest()
        if st.session_state.get("weekly_upload_id") != upload_id:
            for key in (
                "weekly_result", "weekly_current_week_result",
                "weekly_rolling_base_result", "weekly_rolling_base_definition",
            ):
                st.session_state.pop(key, None)
            try:
                st.session_state.weekly_window = read_snapshot(upload.getvalue(), upload.name)
                st.session_state.weekly_upload_id = upload_id
                st.session_state.pop("weekly_reference_attempt", None)
                st.session_state.weekly_price_mode = "Uploaded forecast"
                st.session_state.pop("weekly_load_error", None)
                st.rerun()
            except Exception as exc:
                st.session_state.weekly_load_error = str(exc)

    window = st.session_state.get("weekly_window")
    frame = None
    baseline_frame = None
    display_frame = None
    default_chart_range = None
    frame_error = None
    if window is not None:
        try:
            if _is_rolling_window(window):
                frame = window.optimisation_frame.copy()
                display_frame = window.frame.copy()
                baseline_frame = calendar_week_prices(display_frame, pd.Timestamp(monday, tz=ZONE))
                default_chart_range = [window.default_display_start, window.default_display_end]
            else:
                frame = select_week(window, monday)
                baseline_frame = frame.copy()
                display_frame = frame
        except Exception as exc:
            frame_error = str(exc)
            frame = None
            baseline_frame = None

    saved_runs = st.session_state.get("weekly_actual_runs", [])
    week_date_options = [
        format_english_date(monday + timedelta(days=offset)) for offset in range(7)
    ]
    week_start = pd.Timestamp(monday, tz=ZONE)
    week_end = pd.Timestamp(monday + timedelta(days=7), tz=ZONE)
    eligible_run_dates = [
        monday + timedelta(days=offset) for offset in range(7)
        if monday + timedelta(days=offset) <= now.date()
    ]
    eligible_run_options = [format_english_date(value) for value in eligible_run_dates]
    completed_dates = [
        monday + timedelta(days=offset) for offset in range(7)
        if _to_local_timestamp(datetime.combine(
            monday + timedelta(days=offset + 1), time.min,
        )) <= now
    ]
    completed_date_options = [format_english_date(value) for value in completed_dates]
    saved_replaced_dates = set(st.session_state.get("weekly_actual_replaced_dates", []))
    planned_overrides = dict(st.session_state.get("weekly_planned_overrides", {}))
    passed = [day for day in planned_overrides if day < now.date()]
    if passed:
        # The app assumes plans ran as scheduled, so a passed future override
        # becomes that date's recorded pumping until the operator corrects it.
        for day in passed:
            runs = planned_overrides.pop(day)
            if monday <= day <= monday + timedelta(days=6) and day not in saved_replaced_dates:
                saved_runs = _replace_day_runs(saved_runs, day, runs)
                saved_replaced_dates.add(day)
        st.session_state.weekly_actual_runs = saved_runs
        st.session_state.weekly_actual_replaced_dates = sorted(saved_replaced_dates)
        st.session_state.weekly_planned_overrides = planned_overrides
    # Today's future override, once its date arrives, also defines the pump history.
    history_runs = list(saved_runs)
    history_dates = set(saved_replaced_dates)
    if now.date() in planned_overrides and now.date() not in saved_replaced_dates:
        history_runs += planned_overrides[now.date()]
        history_dates.add(now.date())
    actual_summary = _empty_summary()
    if frame is not None:
        horizon_start = week_start
        horizon_end = week_end
        try:
            actual_summary = summarise_actual_runs(
                saved_runs, horizon_start=horizon_start, horizon_end=horizon_end,
                now=now, flow_lps=flow, power_kw=power, price_frame=display_frame,
            )
        except Exception as exc:
            frame_error = str(exc)

    common_params = dict(
        flow_lps=flow, max_power_kw=power,
        standby_power_kw=standby, minimum_continuous_run_hours=min_run,
        minimum_off_hours=min_stop, minimum_start_interval_hours=0.0,
        minimum_daily_run_hours=min_daily,
        constrain_total_volume=True,
    )
    if baseline_frame is not None and frozen is None:
        attempt = (monday, target, tuple(common_params.items()))
        if (st.session_state.get("weekly_reference_attempt") != attempt
                or st.session_state.get("weekly_optimise", False)):
            st.session_state.weekly_reference_attempt = attempt
            try:
                with st.spinner("Preparing the Original weekly plan…"):
                    frozen = _create_frozen_reference(
                        monday=monday, target=float(target), common_params=common_params, window=window,
                    )
                st.session_state.pop("weekly_reference_error", None)
            except Exception as exc:
                st.session_state.weekly_reference_error = str(exc)
        if frozen is None and st.session_state.get("weekly_reference_error"):
            plan_panel.warning(f"Original weekly plan unavailable: {st.session_state.weekly_reference_error}")

    reference = st.session_state.get("weekly_baseline_result")
    reference_times = pd.DatetimeIndex(frozen.frame["DateTime"]) if frozen is not None else (
        reference.timestamps if reference is not None else None
    )
    reference_volumes = frozen.frame["IntervalVolumeML"].to_numpy(float) if frozen is not None else (
        reference.interval_volume_ml if reference is not None else None
    )
    future_start = pd.Timestamp(frame["DateTime"].iloc[0]) if frame is not None else week_start
    planning_now = future_start
    remaining, variance = _current_week_balance(
        target_ml=float(target), actual_ml=actual_summary.achieved_volume_ml,
        replaced_dates=saved_replaced_dates, reference_timestamps=reference_times,
        reference_volumes=reference_volumes, future_start=future_start,
    )
    correction = VolumeCorrection(variance, remaining)
    compensation_summaries = (
        compensation_day_summaries(display_frame, planning_now)
        if display_frame is not None else []
    )
    selected_compensation_dates: set[date] = set()
    for summary in compensation_summaries:
        key = f"weekly_compensation_day_{summary.day.isoformat()}"
        if key not in st.session_state:
            st.session_state[key] = summary.available_hours > 0
        if st.session_state.get(key, False) and summary.available_hours > 0:
            selected_compensation_dates.add(summary.day)
    selected_compensation_dates -= set(planned_overrides)
    actual_signature = tuple((str(run.start), str(run.end), run.cost_override_aud) for run in saved_runs)
    baseline_current = _weekly_fingerprint(window, monday, {
        **common_params, "weekly_target_ml": float(target), "stage": "calendar-week-baseline",
    }) if baseline_frame is not None else None
    if st.session_state.get("weekly_baseline_fingerprint") != baseline_current:
        st.session_state.pop("weekly_baseline_result", None)
        st.session_state.pop("weekly_result", None)
        st.session_state.pop("weekly_current_week_result", None)
        st.session_state.pop("weekly_rolling_base_result", None)
        st.session_state.pop("weekly_rolling_base_definition", None)
        reference = None
        remaining, variance = _current_week_balance(
            target_ml=float(target), actual_ml=actual_summary.achieved_volume_ml,
            replaced_dates=saved_replaced_dates,
            reference_timestamps=(pd.DatetimeIndex(frozen.frame["DateTime"])
                                  if frozen is not None else None),
            reference_volumes=(frozen.frame["IntervalVolumeML"].to_numpy(float)
                               if frozen is not None else None),
            future_start=future_start,
        )
        correction = VolumeCorrection(variance, remaining)
    rolling_fingerprint_params = {
        **common_params, "weekly_target_ml": float(target), "actual_runs": actual_signature,
        "replaced_dates": tuple(sorted(map(str, saved_replaced_dates))),
        "planning_mode": planning_mode,
        "planned_overrides": tuple(
            (str(day), tuple((str(run.start), str(run.end)) for run in runs))
            for day, runs in sorted(planned_overrides.items())
        ),
        "stage": "rolling-base-then-selected-compensation-v5",
    }
    current = _weekly_fingerprint(window, monday, rolling_fingerprint_params) if frame is not None else None
    if st.session_state.get("weekly_result_fingerprint") != current or current is None:
        st.session_state.pop("weekly_result", None)
        st.session_state.pop("weekly_allocation_result", None)

    if frame is None or baseline_frame is None:
        status_column = None
        optimise_clicked = plan_panel.button(
            "Optimise weekly plan", type="primary", disabled=True,
            key="weekly_optimise",
            help="Load a complete price window before generating the weekly pumping schedule.",
        )
    else:
        action_column, status_column = plan_panel.columns(
            [1.2, 4.8], gap="small", vertical_alignment="center",
        )
        optimise_clicked = action_column.button(
            "Optimise weekly plan", type="primary", width="stretch",
            key="weekly_optimise",
            help=(
                "Creates or refreshes the remaining-week schedule using the selected price data, target, "
                "pump settings and any applied actual-pumping overrides."
            ),
        )
    if (st.session_state.pop("weekly_auto_optimise", False)
            and frame is not None and baseline_frame is not None):
        optimise_clicked = True
    if optimise_clicked:
            st.session_state.pop("weekly_result", None)
            try:
                with st.spinner("Building this week's plan, extending the rolling plan, then applying overrides…"):
                        baseline = run_aemo_weekly_optimization(AEMOWeeklyInputs(
                            timestamps=pd.DatetimeIndex(baseline_frame["DateTime"]),
                            price_aud_per_mwh=baseline_frame["Price"].to_numpy(float),
                            weekly_target_ml=float(target), prorate_partial_days=False,
                            **common_params,
                        ))
                        balance_times = pd.DatetimeIndex(frozen.frame["DateTime"]) if frozen is not None else baseline.timestamps
                        balance_volumes = frozen.frame["IntervalVolumeML"].to_numpy(float) if frozen is not None else baseline.interval_volume_ml
                        balance_states = frozen.frame["PumpOn"].to_numpy(float) if frozen is not None else baseline.pump_on
                        local_remaining, local_variance = _current_week_balance(
                            target_ml=float(target), actual_ml=actual_summary.achieved_volume_ml,
                            replaced_dates=saved_replaced_dates,
                            reference_timestamps=balance_times,
                            reference_volumes=balance_volumes,
                            future_start=pd.Timestamp(frame["DateTime"].iloc[0]),
                        )
                        local_correction = VolumeCorrection(local_variance, local_remaining)
                        interval_volume_ml = flow * 0.5 * 3600 / 1_000_000
                        current_week_prepared = prepare_compensation(
                            display_prices=display_frame,
                            allocation_prices=getattr(window, "allocation_frame", display_frame),
                            now=planning_now,
                            original_times=balance_times,
                            original_pump_on=balance_states,
                            selected_dates=set(),
                            variance_ml=0.0,
                            interval_volume_ml=interval_volume_ml,
                        )
                        boundary_initial_on, boundary_elapsed_steps = _boundary_pump_history(
                            timestamps=balance_times,
                            pump_on=balance_states,
                            horizon_start=current_week_prepared.horizon.timestamps[0],
                            actual_runs=tuple(history_runs),
                            replaced_dates=history_dates,
                        )
                        week_planned = {
                            day: runs for day, runs in planned_overrides.items() if day < week_end.date()
                        }
                        _, current_week_plan = _run_with_planned_overrides(
                            planned=week_planned,
                            flexible_dates={
                                day for day in selected_compensation_dates if day < week_end.date()
                            } if week_planned else set(),
                            daily_floor_steps=int(np.ceil(min_daily / 0.5)),
                            horizon=current_week_prepared.horizon,
                            common_params=common_params,
                            interval_volume_ml=interval_volume_ml,
                            target_steps=current_week_prepared.plan.target_steps,
                            fixed_pump_on=np.full(
                                len(current_week_prepared.horizon.timestamps), np.nan,
                            ),
                            minimum_steps_by_date=(
                                current_week_prepared.plan.minimum_steps_by_date
                            ),
                            maximum_steps_by_date=(
                                current_week_prepared.plan.maximum_steps_by_date
                            ),
                            initial_pump_on=boundary_initial_on,
                            elapsed_state_steps=boundary_elapsed_steps,
                        )
                        horizon = current_week_prepared.horizon
                        six_day_context = None
                        try:
                            rolling_definition = build_rolling_base_definition(
                                timestamps=horizon.timestamps,
                                current_week_times=current_week_plan.timestamps,
                                current_week_pump_on=current_week_plan.pump_on,
                                current_week_end=week_end,
                                weekly_target_ml=float(target),
                                interval_volume_ml=interval_volume_ml,
                                minimum_daily_run_hours=min_daily,
                                minimum_continuous_run_hours=min_run,
                            )
                            fixed = rolling_definition.fixed_pump_on
                            target_steps = rolling_definition.target_steps
                            floors = rolling_definition.minimum_steps_by_date
                        except RollingTailCapacityError:
                            if not _is_rolling_window(window):
                                raise
                            original = pd.Series(balance_states, index=balance_times)
                            active = original.copy()
                            previous = st.session_state.get("weekly_last_success")
                            if previous is not None:
                                prior_plan = previous[1]
                                active = pd.Series(
                                    prior_plan.pump_on, index=prior_plan.timestamps,
                                ).combine_first(original).sort_index()
                            next_original = None
                            if horizon.timestamps[0].normalize() + pd.DateOffset(days=7) > week_end:
                                next_original = load_frozen_schedule(_reference_root(), week_end.date())
                            next_states = (
                                next_original.frame.set_index("DateTime")["PumpOn"]
                                if next_original is not None else original.iloc[:0]
                            )
                            try:
                                horizon, fixed, target_steps, floors = six_day_base(
                                    horizon, original=original, active=active,
                                    next_week_original=next_states, minimum_daily_run_hours=min_daily,
                                )
                            except ValueError as exc:
                                if not planned_overrides:
                                    raise
                                raise ValueError(
                                    "The dates left after the future overrides cannot hold the weekly volume. "
                                    "Remove or shorten an override."
                                ) from exc
                            boundary_initial_on, boundary_elapsed_steps = _boundary_pump_history(
                                timestamps=active.index, pump_on=active.values,
                                horizon_start=horizon.timestamps[0], actual_runs=history_runs,
                                replaced_dates=history_dates,
                            )
                            six_day_context = SixDayContext(horizon, floors, active)
                            rolling_definition = None
                        rolling_allocation, rolling_base = _run_with_planned_overrides(
                            planned=planned_overrides,
                            horizon=horizon,
                            common_params=common_params,
                            interval_volume_ml=interval_volume_ml,
                            target_steps=target_steps,
                            fixed_pump_on=fixed,
                            minimum_steps_by_date=floors,
                            initial_pump_on=boundary_initial_on,
                            elapsed_state_steps=boundary_elapsed_steps,
                        )
                        planned_change_ml = (
                            float(np.rint(rolling_base.pump_on).sum()) - target_steps
                        ) * interval_volume_ml if planned_overrides else 0.0
                        prepared = prepare_compensation(
                            display_prices=display_frame,
                            allocation_prices=getattr(window, "allocation_frame", display_frame),
                            now=planning_now,
                            original_times=rolling_base.timestamps,
                            original_pump_on=rolling_base.pump_on,
                            horizon=horizon,
                            selected_dates=selected_compensation_dates,
                            variance_ml=local_variance,
                            interval_volume_ml=interval_volume_ml,
                        )
                        if abs(local_variance) < 1e-9:
                            allocation_result, result = rolling_allocation, rolling_base
                        else:
                            adjustment_fixed = fixed_states_outside_selected_dates(
                                timestamps=prepared.horizon.timestamps,
                                base_pump_on=prepared.base_pump_on,
                                selected_dates=selected_compensation_dates,
                            )
                            allocation_result, result = _run_bounded_rolling_plan(
                                horizon=prepared.horizon,
                                common_params=common_params,
                                interval_volume_ml=interval_volume_ml,
                                target_steps=prepared.plan.target_steps,
                                fixed_pump_on=adjustment_fixed,
                                minimum_steps_by_date={
                                    day: max(steps, floors.get(day, 0) if six_day_context else 0)
                                    for day, steps in prepared.plan.minimum_steps_by_date.items()
                                },
                                maximum_steps_by_date=(
                                    prepared.plan.maximum_steps_by_date
                                ),
                                initial_pump_on=boundary_initial_on,
                                elapsed_state_steps=boundary_elapsed_steps,
                            )
                st.session_state.weekly_baseline_result = baseline
                st.session_state.weekly_baseline_fingerprint = baseline_current
                st.session_state.weekly_planned_change_ml = planned_change_ml
                st.session_state.weekly_result = result
                st.session_state.weekly_last_success = (monday, result)
                st.session_state.weekly_six_day_context = six_day_context
                st.session_state.weekly_allocation_result = allocation_result
                st.session_state.weekly_current_week_result = current_week_plan
                st.session_state.weekly_rolling_base_result = rolling_base
                st.session_state.weekly_rolling_base_definition = rolling_definition
                st.session_state.weekly_compensation_plan = prepared.plan
                st.session_state.weekly_result_fingerprint = current
                if st.session_state.get("weekly_reoptimisation_pending"):
                    st.session_state.weekly_schedule_changes = _schedule_change_rows(
                        st.session_state.get("weekly_pre_override_result"), result,
                        planning_now,
                    )
                    st.session_state.weekly_schedule_changes_at = now
                    st.session_state.weekly_reoptimisation_pending = False
                reference = baseline
                correction = local_correction
                remaining = local_remaining
            except Exception as exc:
                plan_panel.error(f"No schedule generated: {exc} Check the target, selected dates and available hours.")
                previous = st.session_state.get("weekly_last_success")
                if previous is not None and previous[0] == monday:
                    with plan_panel.expander("Previous successful plan · update failed", expanded=True):
                        st.dataframe(display_run_schedule(build_run_schedule(previous[1], _empty_summary())))

    if frame_error:
        plan_panel.error(frame_error)
    if frame is None or baseline_frame is None:
        with pump_panel:
            render_pump_status(layout="panel")
        plan_panel.info("Load prices to generate the weekly plan.")
        with st.expander("03 · Manual override", expanded=False, key="override_module"):
            st.caption("Load prices to record actual pumping and adjust the schedule.")
        _render_week_comparison(
            monday=monday, now=now, display_frame=display_frame, price_window=window,
            frozen=frozen, result=None,
            saved_runs=saved_runs, saved_replaced_dates=saved_replaced_dates, pump_settings=common_params,
        )
        return

    result = st.session_state.get("weekly_result")
    with pump_panel:
        render_pump_status(original=frozen, rolling=result, actual_runs=saved_runs,
                           replaced_dates=saved_replaced_dates, layout="panel")
    rolling_definition = st.session_state.get("weekly_rolling_base_definition")
    future_volume = result.pumped_volume_ml if result is not None else 0.0
    future_hours = result.pump_hours if result is not None else 0.0
    original_visible = result is None and frozen is not None
    plan_status = "Original weekly plan" if original_visible else "Prices ready"
    metrics = [
        (
            "Original weekly volume" if original_visible else "Scheduled volume",
            f"{frozen.frame['IntervalVolumeML'].sum() if original_visible else future_volume:.2f} ML",
            "Water volume in the displayed plan.",
        ),
        (
            "Original weekly run time" if original_visible else "Scheduled run time",
            f"{frozen.frame['PumpOn'].sum() * 0.5 if original_visible else future_hours:.1f} h",
            "Total pumping hours in the displayed plan.",
        ),
        (
            "Planning mode", planning_mode,
            "Balanced applies a daily minimum. Flexible allows pumping to move between days.",
        ),
        (
            "Plan status", "Plan ready" if result is not None else plan_status,
            "Optimise weekly plan generates a rolling schedule for comparison with the Original.",
        ),
    ]
    with status_column:
        st.markdown(
            "<div class='compact-kpis'>"
            + "".join(
                f"<div class='compact-kpi'><span class='compact-kpi-label'>{label}{_help_icon(help_text)}</span>"
                f"<strong>{value}</strong></div>"
                for label, value, help_text in metrics
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        if result is not None and st.session_state.get("weekly_six_day_context"):
            start = result.timestamps[0].normalize() + pd.DateOffset(days=1)
            st.caption(
                f"Six-day plan · {start:%d %b} to {result.timestamps[-1]:%d %b}. "
                "Today's schedule is locked. Day seven has incomplete forecast prices."
            )
        elif rolling_definition is not None:
            interval_volume_ml = flow * 0.5 * 3600 / 1_000_000
            current_week_base_ml = (
                rolling_definition.current_week_steps * interval_volume_ml
            )
            tail_base_ml = rolling_definition.tail_target_steps * interval_volume_ml
            st.caption(
                "Rolling base: "
                f"{current_week_base_ml:.2f} ML in the rest of this week + "
                f"{tail_base_ml:.2f} ML after Sunday. "
                "The second amount is the weekly target minus the remaining plan for this week."
            )

    planned_change_ml = st.session_state.get("weekly_planned_change_ml", 0.0)
    if result is not None and planned_overrides and abs(planned_change_ml) > 0.005:
        plan_panel.warning(
            f"With the future overrides, the plan pumps {abs(planned_change_ml):.2f} ML "
            f"{'less' if planned_change_ml < 0 else 'more'} than the target. "
            "The other dates cannot absorb the difference within the pump limits."
        )

    with plan_panel:
        _panel_title(
            "Weekly price and pumping window",
            "The lines show electricity prices. The shaded windows show when pumping is planned, blocked or replaced by an operator override.",
        )
        st.plotly_chart(
            build_weekly_figure(
                display_frame, result, saved_runs, default_chart_range,
                baseline_result=frozen, replaced_dates=saved_replaced_dates,
                planned_overrides=planned_overrides,
            ),
            width="stretch",
            config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False},
        )
        st.caption(
            "The default view is the selected Monday-to-Sunday week. Drag the range slider to inspect "
            "the additional forecast days. Pale green is the original weekly plan; stronger green "
            "with a dashed border is the adjusted rolling plan; blue shows recorded overrides, and blue "
            "with a dashed border shows future overrides."
        )
    override_label = "03 · Manual override"
    if saved_replaced_dates:
        count = len(saved_replaced_dates)
        variance = correction.actual_minus_planned_ml
        balance = f"{abs(variance):.2f} ML to catch up" if variance < 0 else f"{variance:.2f} ML ahead of plan"
        if abs(variance) < 0.005:
            balance = "Volume on target"
        override_label += f" · {count} override{'s' if count != 1 else ''} applied · {balance}"
    if planned_overrides:
        override_label += f" · {len(planned_overrides)} future date{'s' if len(planned_overrides) != 1 else ''} fixed"
    override_panel = st.expander(override_label, expanded=False, key="override_module")
    with override_panel:
        horizon_context = st.session_state.get("weekly_six_day_context")
        last_planned_day = horizon_context.horizon.timestamps[-1].date() if horizon_context else date.max
        _render_future_overrides(
            planned=planned_overrides,
            available_dates=[
                item.day for item in compensation_summaries
                if item.available_hours >= 23 and item.day > now.date() and item.day <= last_planned_day
            ],
            result=result, frozen=frozen, flow_lps=flow,
            minimum_run_hours=min_run, minimum_stop_hours=min_stop,
            ready=frame is not None and frozen is not None,
        )
        _panel_title(
            "Past dates and today",
            "Record what actually happened. The entry replaces that day's original plan.", subpanel=True,
        )
        if frozen is None:
            st.info("Optimise once to create the original weekly plan.")
        selectable_dates = eligible_run_options or week_date_options
        default_override_day = min(max(now.date(), monday), monday + timedelta(days=6))
        selected_override_label = st.selectbox(
            "Date", options=selectable_dates,
            index=(eligible_run_dates.index(default_override_day)
                   if default_override_day in eligible_run_dates else 0),
            key=f"weekly_override_date_{monday}",
            help="Only dates in the selected week that have started can be overridden.",
        )
        selected_override_day = parse_english_date(selected_override_label)
        applied_for_day = selected_override_day in saved_replaced_dates
        applied_runs = _runs_touching_day(saved_runs, selected_override_day)
        draft_runs = (
            applied_runs if applied_for_day else
            schedule_runs_for_day(frozen, selected_override_day) if frozen is not None else []
        )
        st.caption(
            "Applied Actual" if applied_for_day
            else "Draft from original weekly plan"
        )
        no_pumping = st.checkbox(
            "No pumping",
            value=applied_for_day and not applied_runs,
            key=(f"weekly_override_zero_{monday}_{selected_override_day}_"
                 f"{st.session_state.get('weekly_actual_editor_version', 0)}"),
            help="Select this when the pump did not run at all on the chosen date.",
        )
        override_editor = st.data_editor(
            _override_editor_frame(draft_runs), num_rows="dynamic", hide_index=True,
            width="stretch", disabled=no_pumping,
            key=(f"weekly_override_editor_{monday}_{selected_override_day}_"
                 f"{st.session_state.get('weekly_actual_editor_version', 0)}"),
            column_config={
                "Start": st.column_config.TimeColumn("Start", format="HH:mm", step=1800),
                "End": st.column_config.TimeColumn("End", format="HH:mm", step=1800),
            },
        )
        with st.expander("Advanced"):
            daily_cost_override = st.number_input(
                "Actual daily cost override (AUD)", min_value=0.0, value=0.0,
                step=10.0,
                key=f"weekly_override_cost_{monday}_{selected_override_day}",
                help=(
                    "Optional known total electricity cost for this day's actual pumping. Leave at $0 "
                    "to estimate cost from the available actual electricity prices."
                ),
            )
            st.caption("Leave at $0 to calculate cost from Actual prices.")
        if st.button(
            "Apply override", type="primary", width="stretch",
            disabled=frame is None or selected_override_day > now.date(),
            key="weekly_apply_override",
            help="Saves the entered actual run windows and replaces the original plan for this date.",
        ):
            try:
                day_replacements = _runs_from_override_editor(
                    override_editor, selected_override_day,
                    no_pumping=no_pumping,
                    daily_cost_override_aud=(
                        float(daily_cost_override) if daily_cost_override > 0 else None
                    ),
                )
                candidate_runs = _replace_day_runs(
                    saved_runs, selected_override_day, day_replacements,
                )
                summarise_actual_runs(
                    candidate_runs, horizon_start=week_start, horizon_end=week_end,
                    now=now, flow_lps=flow, power_kw=power, price_frame=display_frame,
                )
                replaced_dates = set(saved_replaced_dates)
                replaced_dates.add(selected_override_day)
                replaced_dates.update(replacement_dates_for_runs(day_replacements))
                active_plan = st.session_state.get("weekly_result")
                if active_plan is not None or not st.session_state.get(
                    "weekly_reoptimisation_pending", False
                ):
                    st.session_state.weekly_pre_override_result = active_plan
                    st.session_state.weekly_schedule_change_reference_available = (
                        active_plan is not None
                    )
                st.session_state.weekly_actual_runs = candidate_runs
                st.session_state.weekly_planned_overrides = {
                    day: runs for day, runs in planned_overrides.items() if day not in replaced_dates
                }
                st.session_state.weekly_actuals_applied = True
                st.session_state.weekly_actual_replaced_dates = sorted(replaced_dates)
                st.session_state.weekly_reoptimisation_pending = True
                st.session_state.pop("weekly_result", None)
                st.session_state.pop("weekly_schedule_changes", None)
                st.session_state.pop("weekly_schedule_changes_at", None)
                st.session_state.weekly_actual_editor_version = (
                    st.session_state.get("weekly_actual_editor_version", 0) + 1
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Override not applied: {exc}")

        def stage_override_removal(updated_runs, updated_dates) -> None:
            active_plan = st.session_state.get("weekly_result")
            if active_plan is not None or not st.session_state.get(
                "weekly_reoptimisation_pending", False
            ):
                st.session_state.weekly_pre_override_result = active_plan
                st.session_state.weekly_schedule_change_reference_available = (
                    active_plan is not None
                )
            st.session_state.weekly_actual_runs = updated_runs
            st.session_state.weekly_actuals_applied = bool(updated_dates)
            st.session_state.weekly_actual_replaced_dates = sorted(updated_dates)
            st.session_state.weekly_reoptimisation_pending = True
            st.session_state.pop("weekly_result", None)
            st.session_state.pop("weekly_schedule_changes", None)
            st.session_state.pop("weekly_schedule_changes_at", None)
            st.session_state.weekly_actual_editor_version = (
                st.session_state.get("weekly_actual_editor_version", 0) + 1
            )

        _panel_title(
            "Applied overrides this week",
            "Shows every date where the operator replaced the original plan with actual pumping information.",
            subpanel=True,
        )
        override_rows = _override_summary_rows(saved_replaced_dates, saved_runs, flow)
        if not override_rows:
            st.caption("No overrides applied this week.")
        for item in override_rows:
            with st.container(border=True):
                summary, remove = st.columns([6, 1], vertical_alignment="center")
                with summary:
                    st.markdown(f"**{item['date_label']}**")
                    st.caption(f"{item['detail']} · {item['meta']}")
                if remove.button(
                    "×", key=f"weekly_remove_override_{item['day']}",
                    help=f"Cancel the override for {item['date_label']}",
                    width="stretch",
                ):
                    restored_dates = set(saved_replaced_dates)
                    restored_dates.discard(item["day"])
                    stage_override_removal(
                        _replace_day_runs(saved_runs, item["day"], []),
                        restored_dates,
                    )
                    st.rerun()

        if st.button(
            "Restore all overrides", type="secondary", width="stretch",
            disabled=not saved_replaced_dates,
            key="weekly_restore_all_overrides",
            help="Removes every actual-pumping override and returns all dates to the original weekly plan.",
        ):
            stage_override_removal([], set())
            st.rerun()

        _panel_title(
            "Days available for catch-up",
            "Choose the future dates where the app may change the rolling base after a shortfall or excess pumping.",
            subpanel=True,
        )
        six_day_context = (
            st.session_state.get("weekly_six_day_context")
            if st.session_state.get("weekly_rolling_base_result") is not None else None
        )
        if six_day_context:
            st.caption("Today's schedule is locked. Select dates within the six-day plan for catch-up.")
            last_day = six_day_context.horizon.timestamps[-1].date()
            compensation_summaries = [item for item in compensation_summaries if item.day <= last_day]
            selected_compensation_dates = {day for day in selected_compensation_dates if day <= last_day}
        else:
            st.caption(
                "The rolling base first keeps this week's remaining plan and optimises the days after Sunday. "
                "Only the override difference is then spread across the selected dates."
            )
        for row_start in range(0, len(compensation_summaries), 2):
            compensation_columns = st.columns(2, gap="small")
            for column, summary in zip(
                compensation_columns,
                compensation_summaries[row_start:row_start + 2],
            ):
                available = summary.available_hours > 0 and summary.day not in planned_overrides
                if summary.day in planned_overrides:
                    option_label = f"{ENGLISH_WEEKDAYS[summary.day.weekday()]} {summary.day:%d %b} · fixed by override"
                    option_help = "This date has a future override, so it is not changed."
                elif available and summary.low_price_start is not None:
                    option_label = (
                        f"{ENGLISH_WEEKDAYS[summary.day.weekday()]} {summary.day:%d %b} · "
                        f"${summary.mean_price_aud_per_mwh:,.0f} · {summary.low_price_window_hours:g}h"
                    )
                    option_help = (
                        f"Forecast average ${summary.mean_price_aud_per_mwh:,.2f}/MWh. "
                        f"Longest low-price window {summary.low_price_window_hours:g} hours. "
                        f"{summary.available_hours:g} forecast hours available."
                    )
                else:
                    option_label = f"{ENGLISH_WEEKDAYS[summary.day.weekday()]} {summary.day:%d %b} · no data"
                    option_help = "No forecast intervals are available for this date."
                with column:
                    st.checkbox(
                        option_label,
                        key=f"weekly_compensation_day_{summary.day.isoformat()}",
                        disabled=not available,
                        help=option_help,
                    )

        compensation_ml = -correction.actual_minus_planned_ml
        variance_col, compensation_col = st.columns(2, gap="small")
        variance_col.metric(
            "Pumping completed vs plan",
            f"{correction.actual_minus_planned_ml:+.2f} ML",
            help=(
                "Actual pumped volume minus the volume in the original plan for overridden dates. "
                "Positive means more water was pumped; negative means less."
            ),
        )
        compensation_col.metric(
            "Change needed in future plan",
            f"{compensation_ml:+.2f} ML",
            help=(
                "The volume that must be added to or removed from the selected future dates. "
                "Positive means add pumping; negative means reduce pumping."
            ),
        )
        st.caption(
            f"Volume still required this week: {remaining:.2f} ML · "
            f"{len(selected_compensation_dates)} catch-up dates selected"
        )
        if st.session_state.get("weekly_reoptimisation_pending"):
            st.info("Override saved. Apply the compensation to update the future plan.")
        if st.button(
            "Reoptimise selected dates", type="secondary", width="stretch",
            disabled=(
                frame is None
                or frozen is None
                or abs(correction.actual_minus_planned_ml) < 1e-9
            ),
            key="weekly_reoptimise_after_override",
            help=(
                "Starts from the rolling base plan and recalculates only the selected future dates "
                "to account for the recorded pumping difference."
            ),
        ):
            try:
                visible_plan_before_update = st.session_state.get("weekly_result")
                if visible_plan_before_update is None:
                    visible_plan_before_update = st.session_state.get(
                        "weekly_pre_override_result"
                    )
                with st.spinner("Applying compensation across the selected dates…"):
                    rolling_base = st.session_state.get("weekly_rolling_base_result")
                    if rolling_base is None:
                        raise ValueError(
                            "Create the Rolling base plan with Optimise weekly plan first."
                        )
                    interval_volume_ml = flow * 0.5 * 3600 / 1_000_000
                    prepared = prepare_compensation(
                        display_prices=display_frame,
                        allocation_prices=getattr(window, "allocation_frame", display_frame),
                        now=planning_now,
                        original_times=rolling_base.timestamps,
                        original_pump_on=rolling_base.pump_on,
                        horizon=six_day_context.horizon if six_day_context else None,
                        selected_dates=selected_compensation_dates,
                        variance_ml=correction.actual_minus_planned_ml,
                        interval_volume_ml=interval_volume_ml,
                    )
                    adjustment_fixed = fixed_states_outside_selected_dates(
                        timestamps=prepared.horizon.timestamps,
                        base_pump_on=prepared.base_pump_on,
                        selected_dates=selected_compensation_dates,
                    )
                    history = (
                        six_day_context.active_history if six_day_context
                        else frozen.frame.set_index("DateTime")["PumpOn"]
                    )
                    boundary_initial_on, boundary_elapsed_steps = _boundary_pump_history(
                        timestamps=history.index,
                        pump_on=history.values,
                        horizon_start=prepared.horizon.timestamps[0],
                        actual_runs=tuple(history_runs),
                        replaced_dates=history_dates,
                    )
                    compensation_floors = prepared.plan.minimum_steps_by_date.copy()
                    if six_day_context:
                        for day, floor in six_day_context.daily_floors.items():
                            compensation_floors[day] = max(compensation_floors[day], floor)
                    allocation_result, revised = _run_bounded_rolling_plan(
                        horizon=prepared.horizon,
                        common_params=common_params,
                        interval_volume_ml=interval_volume_ml,
                        target_steps=prepared.plan.target_steps,
                        fixed_pump_on=adjustment_fixed,
                        minimum_steps_by_date=compensation_floors,
                        maximum_steps_by_date=prepared.plan.maximum_steps_by_date,
                        initial_pump_on=boundary_initial_on,
                        elapsed_state_steps=boundary_elapsed_steps,
                    )
                st.session_state.weekly_result = revised
                st.session_state.weekly_last_success = (monday, revised)
                st.session_state.weekly_allocation_result = allocation_result
                st.session_state.weekly_compensation_plan = prepared.plan
                st.session_state.weekly_result_fingerprint = current
                st.session_state.weekly_schedule_changes = _schedule_change_rows(
                    visible_plan_before_update, revised, planning_now,
                )
                st.session_state.weekly_schedule_change_reference_available = (
                    visible_plan_before_update is not None
                )
                st.session_state.weekly_schedule_changes_at = now
                st.session_state.weekly_reoptimisation_pending = False
                st.rerun()
            except Exception as exc:
                st.error(f"Rolling plan not updated: {exc}")

    schedule_changes = st.session_state.get("weekly_schedule_changes")
    changes_at = st.session_state.get("weekly_schedule_changes_at")
    if schedule_changes is not None:
        with override_panel:
            _panel_title(
                "Schedule changes after latest update",
                "Compares the current plan with the plan shown in the chart immediately before Reoptimise selected dates was applied.",
            )
            if changes_at is not None:
                st.caption(
                    f"Updated {_to_local_timestamp(changes_at):%a %d %b %H:%M} · "
                    "compared with the plan previously shown above"
                )
            if not st.session_state.get(
                "weekly_schedule_change_reference_available", False
            ):
                st.info("The plan was reoptimised, but no earlier rolling plan was available for comparison.")
            elif schedule_changes:
                changes_frame = pd.DataFrame(schedule_changes)
                st.dataframe(
                    changes_frame, hide_index=True, width="stretch",
                    column_config={
                        "Hours change": st.column_config.NumberColumn(format="%+.1f h"),
                        "Volume change (ML)": st.column_config.NumberColumn(format="%+.2f ML"),
                    },
                )
            else:
                st.success("No future pumping windows changed after reoptimisation.")

    _render_week_comparison(
        monday=monday, now=now, display_frame=display_frame, price_window=window,
        frozen=frozen, result=result,
        saved_runs=saved_runs, saved_replaced_dates=saved_replaced_dates, pump_settings=common_params,
    )

    schedule = build_run_schedule(result, actual_summary)
    displayed_schedule = display_run_schedule(schedule)
    with st.expander("Schedule details", expanded=False):
        _panel_title(
            "Current pumping schedule",
            "Lists completed override runs and future planned runs in time order. Download the CSV for handover or record keeping.",
        )
        if schedule.empty:
            st.info("Apply actual runs or optimise the remaining week to populate the schedule.")
        else:
            st.dataframe(
                displayed_schedule.round({
                    "Duration (h)": 2, "Volume (ML)": 2, "Actual cost (AUD)": 2,
                }),
                hide_index=True, width="stretch",
            )
            st.download_button(
                "Download weekly schedule CSV", displayed_schedule.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"burrier_weekly_schedule_{monday}.csv", mime="text/csv",
                help="Downloads the current combined schedule, including recorded actual runs and future planned runs.",
            )
        if result is not None:
            st.caption(
                f"Weekly target {target:.2f} ML · pumping completed vs original plan "
                f"{correction.actual_minus_planned_ml:+.2f} ML · volume still required {remaining:.2f} ML · "
                f"future scheduled volume {future_volume:.2f} ML."
            )
