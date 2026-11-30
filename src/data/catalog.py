"""Product catalog for StockAIPilot.

The original M5 dataset anonymises item identities. The first 12 curated entries
retain their existing illustrative names. Other FOODS SKUs are given stable,
representative grocery names in product_catalog.csv for a consistent dashboard.
Those additional names are synthetic labels, not verified Walmart descriptions.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel


class Product(BaseModel):
    """Display metadata for one item."""
    item_id: str
    name: str
    department: str = "Unknown"
    unit: str = "unit"
    perishable: bool = False
    curated: bool = False  # hand-picked demo profile (kept first when choosing demo items)
    profile_note: str = ""

    @property
    def is_named(self) -> bool:
        """Whether the item has a display name other than its code."""
        return self.name != self.item_id

    @property
    def label(self) -> str:
        """Readable name with the unchanged unique SKU (just the SKU when unnamed)."""
        return f"{self.name} ({self.item_id})" if self.is_named else self.item_id


def fallback_product(item_id: str) -> Product:
    """Fallback for SKUs absent from the catalogue: the item code is the name.

    A generic placeholder name would make every unknown SKU look like the same
    product in headlines and explanations, so the code is shown instead.
    """
    return Product(
        item_id=item_id,
        name=item_id,
        department="Unknown",
        unit="unit",
        perishable=False,
        profile_note="Not in the product catalogue; shown by its item code.",
    )


def load_catalog(path: Path) -> dict[str, Product]:
    """Load the full product catalogue keyed by the original M5 item ID."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype={"item_id": str}).fillna("")
    catalog: dict[str, Product] = {}
    for _, row in df.iterrows():
        item_id = str(row["item_id"]).strip()
        if not item_id:
            continue
        catalog[item_id] = Product(
            item_id=item_id,
            name=row["product_name"] or fallback_product(item_id).name,
            department=row.get("department") or "Unknown",
            unit=row.get("unit") or "unit",
            perishable=str(row.get("perishable", "")).lower() == "true",
            curated=str(row.get("curated", "")).lower() == "true",
            profile_note=row.get("profile_note", ""),
        )
    return catalog
