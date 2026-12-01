"""Deterministic simulated stock and supplier parameters for M5 products.

M5 contains sales and prices, not real stock positions or supplier terms.
Generated values are therefore explicitly marked as simulated.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.logging.logger import get_logger

logger = get_logger(__name__)
INVENTORY_PARAM_COLUMNS = [
    "item_id", "on_hand", "on_order", "on_order_eta_days", "lead_time_days",
    "lead_time_std", "moq", "pack_size", "unit_cost", "holding_cost_rate", "is_simulated",
]


def simulate_inventory_params(sales: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Generate exactly one deterministic inventory row for each SKU in sales."""
    required = {"item_id", "date", "units"}
    missing = required - set(sales.columns)
    if missing:
        raise ValueError(f"Sales data missing required inventory inputs: {sorted(missing)}")
    if sales.empty:
        return pd.DataFrame(columns=INVENTORY_PARAM_COLUMNS)

    frame = sales.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["units"] = pd.to_numeric(frame["units"], errors="coerce").fillna(0).clip(lower=0)
    last_date = frame["date"].max()
    recent = frame[frame["date"] > last_date - pd.Timedelta(days=28)]
    if recent.empty:
        recent = frame
    rng = np.random.default_rng(seed)
    cover_profiles = [0.4, 0.7, 1.0, 1.5, 2.5, 4.0]
    rows = []

    for idx, (item_id, group) in enumerate(recent.groupby("item_id", sort=True)):
        mean_daily = max(float(group["units"].mean()), 0.5)
        if "sell_price" in group and group["sell_price"].notna().any():
            price = float(group["sell_price"].dropna().iloc[-1])
        else:
            price = 3.0
        lead_time = int(rng.integers(2, 11))
        cover = cover_profiles[idx % len(cover_profiles)] * rng.uniform(0.85, 1.15)
        pack_size = int(rng.choice([6, 12, 24]))
        has_open_order = idx % 4 == 1
        rows.append({
            "item_id": str(item_id),
            "on_hand": int(round(mean_daily * 7 * cover)),
            "on_order": int(round(mean_daily * lead_time)) if has_open_order else 0,
            "on_order_eta_days": int(rng.integers(1, lead_time + 1)) if has_open_order else 0,
            "lead_time_days": lead_time,
            "lead_time_std": round(float(rng.uniform(0.3, 0.3 * lead_time)), 2),
            "moq": int(pack_size * rng.choice([1, 2, 4])),
            "pack_size": pack_size,
            "unit_cost": round(price * 0.65, 2),
            "holding_cost_rate": 0.25,
            "is_simulated": True,
        })

    result = pd.DataFrame(rows, columns=INVENTORY_PARAM_COLUMNS)
    if result["item_id"].duplicated().any():
        raise ValueError("Inventory simulation produced duplicate SKU rows.")
    expected = set(frame["item_id"].astype(str).unique())
    actual = set(result["item_id"].astype(str))
    if expected != actual:
        missing = sorted(expected - actual)[:10]
        raise ValueError(f"Inventory simulation SKU mismatch. Missing={missing}")
    logger.info("inventory_params_simulated", items=len(result), seed=seed)
    return result


def save_inventory_params(params: pd.DataFrame, path: Path) -> Path:
    """Validate and persist one inventory parameter row per SKU."""
    missing = set(INVENTORY_PARAM_COLUMNS) - set(params.columns)
    if missing:
        raise ValueError(f"Inventory parameters missing columns: {sorted(missing)}")
    clean = params[INVENTORY_PARAM_COLUMNS].copy()
    clean["item_id"] = clean["item_id"].astype(str)
    if clean["item_id"].duplicated().any():
        duplicates = clean.loc[clean["item_id"].duplicated(False), "item_id"].unique().tolist()
        raise ValueError(f"Duplicate inventory parameter SKUs: {duplicates[:10]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.sort_values("item_id").to_csv(path, index=False)
    return path


def load_inventory_params(path: Path) -> pd.DataFrame:
    """Read inventory parameters and reject duplicate SKU entries."""
    params = pd.read_csv(path)
    missing = set(INVENTORY_PARAM_COLUMNS) - set(params.columns)
    if missing:
        raise ValueError(f"Inventory CSV missing columns: {sorted(missing)}")
    if params["item_id"].astype(str).duplicated().any():
        raise ValueError(f"Inventory CSV contains duplicate SKUs: {path}")
    return params
