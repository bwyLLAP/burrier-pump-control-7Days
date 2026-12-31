"""Operator-fixed pumping on future dates, with the other dates replanned around it."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .weekly_actuals import ActualPumpRun

ZONE = "Australia/Sydney"
STEP = pd.Timedelta(minutes=30)
# How far a target may move, in half-hours, when run-length limits make it unreachable.
TARGET_SEARCH_STEPS = 16


@dataclass(frozen=True)
class PlannedConstraints:
    target_steps: int
    fixed_pump_on: np.ndarray
    minimum_steps_by_date: dict[date, int]
    maximum_steps_by_date: dict[date, int]


def _local(index) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(index)
    return index.tz_localize(ZONE) if index.tz is None else index.tz_convert(ZONE)


def _blocked(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((index.weekday < 5) & (index.hour >= 16) & (index.hour < 20))


def shift_runs_to_day(runs, day: date) -> list[ActualPumpRun]:
    """Copy one day's run windows onto another local date."""
    copied = []
    for run in runs:
        start = pd.Timestamp(run.start).tz_convert(ZONE)
        end = pd.Timestamp(run.end).tz_convert(ZONE)
        extra = (end.date() - start.date()).days
        copied.append(ActualPumpRun(
            start=pd.Timestamp.combine(day, start.time()).tz_localize(ZONE),
            end=pd.Timestamp.combine(day + timedelta(days=extra), end.time()).tz_localize(ZONE),
        ))
    return copied


def validate_planned_overrides(
    planned: dict[date, list[ActualPumpRun]], *, minimum_run_hours: float, minimum_stop_hours: float,
) -> None:
    """Reject windows the pump rules cannot accept, before replanning around them.

    A window touching midnight next to a free date is left to the optimiser,
    which can extend it into that date.
    """
    merged: list[list[pd.Timestamp]] = []
    for day in sorted(planned):
        day_end = pd.Timestamp(day + timedelta(days=1)).tz_localize(ZONE)
        previous_end = None
        for run in sorted(planned[day], key=lambda item: item.start):
            start, end = pd.Timestamp(run.start).tz_convert(ZONE), pd.Timestamp(run.end).tz_convert(ZONE)
            label = f"{start:%a %d %b %H:%M}–{end:%H:%M}"
            if start != start.floor("30min") or end != end.floor("30min"):
                raise ValueError(f"{label}: use half-hour times for future overrides.")
            if start.date() != day or end > day_end or end <= start:
                raise ValueError(f"{label}: each window must stay within its own date.")
            if previous_end is not None and start < previous_end:
                raise ValueError(f"{label}: windows cannot overlap.")
            if _blocked(pd.date_range(start, end, freq="30min", inclusive="left")).any():
                raise ValueError(f"{label}: weekday 16:00–20:00 is blocked for pumping.")
            previous_end = end
            if merged and merged[-1][1] == start:
                merged[-1][1] = end
            else:
                merged.append([start, end])

    def free_neighbour(stamp: pd.Timestamp, day: date) -> bool:
        return stamp == stamp.normalize() and day not in planned

    for position, (start, end) in enumerate(merged):
        extendable = (
            free_neighbour(start, start.date() - timedelta(days=1)) or free_neighbour(end, end.date())
        )
        hours = (end - start) / pd.Timedelta(hours=1)
        if hours + 1e-9 < minimum_run_hours and not extendable:
            raise ValueError(
                f"{start:%a %d %b %H:%M}–{end:%H:%M} lasts {hours:g} h. "
                f"The minimum run time is {minimum_run_hours:g} h."
            )
        if position:
            before = merged[position - 1][1]
            gap = (start - before) / pd.Timedelta(hours=1)
            if gap + 1e-9 < minimum_stop_hours:
                raise ValueError(
                    f"The stop from {before:%a %d %b %H:%M} to {start:%H:%M} lasts {gap:g} h. "
                    f"The minimum stop time is {minimum_stop_hours:g} h."
                )


def constrain_to_planned(
    *, timestamps, fixed_pump_on, target_steps: int,
    minimum_steps_by_date: dict[date, int], maximum_steps_by_date: dict[date, int] | None,
    planned: dict[date, list[ActualPumpRun]], flexible_dates: set[date] = frozenset(),
    daily_floor_steps: int = 0,
) -> PlannedConstraints:
    """Fix overridden dates and let ``flexible_dates`` absorb the volume difference.

    The requested total is kept whenever the remaining dates can hold it.
    """
    index = _local(timestamps)
    days = np.asarray(index.date)
    fixed = np.asarray(fixed_pump_on, dtype=float).copy()
    minimum = dict(minimum_steps_by_date)
    maximum = dict(maximum_steps_by_date or {})
    blocked = _blocked(index)
    for day in flexible_dates:
        mask = days == day
        if day in planned or not mask.any():
            continue
        minimum[day] = min(int(np.ceil(daily_floor_steps * min(1.0, mask.sum() / 48))), int((mask & ~blocked).sum()))
        maximum[day] = int(mask.sum())
    for day, runs in planned.items():
        mask = days == day
        if not mask.any():
            continue
        states = np.zeros(len(index))
        for run in runs:
            states[np.asarray((index >= run.start) & (index < run.end))] = 1.0
        fixed[mask] = states[mask]
        minimum[day] = maximum[day] = int(states[mask].sum())
    lower = upper = 0
    for day in pd.unique(days):
        mask = days == day
        on = int(np.nansum(fixed[mask]))
        room = int((mask & np.isnan(fixed) & ~blocked).sum())
        low = max(on, minimum.get(day, 0))
        lower += low
        upper += max(low, min(on + room, maximum.get(day, on + room)))
    return PlannedConstraints(min(max(int(target_steps), lower), upper), fixed, minimum, maximum)


def solve_nearest_target(solve, target_steps: int):
    """Try the exact target first, then the nearest reachable ones.

    Minimum run lengths can make a few half-hour totals impossible once some
    dates are fixed. Extra pumping is tried before less pumping.
    """
    first_error = None
    offsets = [0] + [sign * step for step in range(1, TARGET_SEARCH_STEPS + 1) for sign in (1, -1)]
    for offset in offsets:
        if target_steps + offset < 0:
            continue
        try:
            return solve(target_steps + offset)
        except RuntimeError as exc:
            first_error = first_error or exc
    raise ValueError(
        "The remaining dates cannot be planned around these future overrides. "
        "Change or remove an override, or allow more dates."
    ) from first_error
