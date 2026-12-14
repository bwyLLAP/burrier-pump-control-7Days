"""Estimated Bamarang storage from the displayed schedule; no level telemetry.

Storage is a planning indication only. It starts from an operator-entered level
at Monday 00:00, adds pumped water while the schedule shows the pump ON and
removes a constant daily demand. Unknown schedule coverage is treated as OFF.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .pump_status import local_time

RESERVOIR_CAPACITY_ML = 3800.0
RESERVOIR_MIN_FRACTION = 0.90
DEFAULT_START_STORAGE_ML = 3610.0
# Mean daily Bamarang consumption by month, from 2025 SCADA "Yesterday" records.
MONTHLY_DEMAND_2025_ML = {
    1: 29.3, 2: 21.9, 3: 22.7, 4: 26.2, 5: 30.2, 6: 28.9,
    7: 22.0, 8: 21.0, 9: 22.9, 10: 23.7, 11: 24.4, 12: 29.1,
}


def default_daily_demand_ml(month: int) -> float:
    return MONTHLY_DEMAND_2025_ML[int(month)]


@dataclass(frozen=True)
class ReservoirTrajectory:
    points: list[tuple[pd.Timestamp, float]]
    capacity_ml: float
    minimum_ml: float
    start_ml: float
    daily_demand_ml: float
    flow_lps: float

    def payload(self, *, demand_label: str) -> dict:
        return {
            "points": [[int(t.timestamp() * 1000), round(v, 3)] for t, v in self.points],
            "capacity": self.capacity_ml,
            "minimum": self.minimum_ml,
            "start": self.start_ml,
            "startTime": int(self.points[0][0].timestamp() * 1000) if self.points else None,
            "demand": self.daily_demand_ml,
            "demandLabel": demand_label,
            "inflowPerHour": self.flow_lps * 3600 / 1_000_000,
        }


def estimate_storage(
    windows,
    *,
    anchor,
    start_ml: float = DEFAULT_START_STORAGE_ML,
    daily_demand_ml: float,
    flow_lps: float,
    capacity_ml: float = RESERVOIR_CAPACITY_ML,
    min_fraction: float = RESERVOIR_MIN_FRACTION,
) -> ReservoirTrajectory:
    """Piecewise-linear storage at every schedule boundary from ``anchor``.

    Rates are constant inside each operating window, so linear interpolation
    between the returned points is exact for the stated assumptions.
    """
    if flow_lps <= 0 or daily_demand_ml < 0 or start_ml < 0 or capacity_ml <= 0:
        raise ValueError("Reservoir estimate needs positive flow and capacity and non-negative levels.")
    anchor = local_time(anchor)
    inflow_per_hour = flow_lps * 3600 / 1_000_000
    demand_per_hour = daily_demand_ml / 24
    spans = [(max(w.start, anchor), w.end, w.on is True) for w in windows if w.end > anchor]
    points = [(anchor, float(start_ml))]
    level, cursor = float(start_ml), anchor
    for start, end, on in spans:
        if start > cursor:  # gap before coverage: demand only
            level -= demand_per_hour * (start - cursor).total_seconds() / 3600
            points.append((start, level))
        hours = (end - start).total_seconds() / 3600
        level += ((inflow_per_hour if on else 0.0) - demand_per_hour) * hours
        points.append((end, level))
        cursor = end
    return ReservoirTrajectory(
        points=points, capacity_ml=capacity_ml, minimum_ml=capacity_ml * min_fraction,
        start_ml=float(start_ml), daily_demand_ml=float(daily_demand_ml), flow_lps=float(flow_lps),
    )
