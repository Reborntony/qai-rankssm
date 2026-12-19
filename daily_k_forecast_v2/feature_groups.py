"""Same-session groups for the daily continuous inputs and pattern events."""
from typing import Dict, List, Sequence

FEATURE_GROUPS = {
    "candle_geometry": (
        "log_open", "log_high", "log_low", "log_close", "body_pct", "range_pct", "body_range_ratio",
        "upper_shadow_ratio", "lower_shadow_ratio", "close_location", "gap_pct", "inside_bar", "outside_bar",
    ),
    "activity": (
        "log_volume", "log_amount", "volume_ratio_5", "volume_ratio_20", "volume_percentile_20",
        "volume_percentile_60",
    ),
    "trend_volatility": (
        "return_1", "return_2", "return_3", "return_5", "return_10", "return_20", "range_ratio_5",
        "range_ratio_20", "body_ratio_5", "body_ratio_20", "trend_slope_5", "trend_slope_20",
        "trend_slope_60", "atr_pct_14", "atr_pct_20", "consecutive_up_3", "consecutive_down_3",
    ),
    "price_location": (
        "close_position_20", "close_position_60", "close_position_120", "distance_high_20", "distance_low_20",
        "distance_high_60", "distance_low_60", "distance_high_120", "distance_low_120", "ma_gap_5", "ma_gap_20",
        "ma_gap_60",
    ),
    "pattern_events": tuple(f"attachment_{index:03d}" for index in range(1, 104)),
}


def group_feature_indices(names: Sequence[str]) -> Dict[str, List[int]]:
    group_by_name = {name: group for group, members in FEATURE_GROUPS.items() for name in members}
    if len(group_by_name) != sum(map(len, FEATURE_GROUPS.values())) or len(set(names)) != len(names):
        raise ValueError("Feature names and group assignments must be unique")
    groups: Dict[str, List[int]] = {group: [] for group in FEATURE_GROUPS}
    for index, name in enumerate(names):
        if name not in group_by_name:
            raise ValueError(f"Missing same-session group for {name}")
        groups[group_by_name[name]].append(index)
    return {group: indices for group, indices in groups.items() if indices}
