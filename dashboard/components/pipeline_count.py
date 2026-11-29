"""Helpers for running the StockAIPilot pipeline for a requested product count."""
from __future__ import annotations

from dashboard.components.state import _remember, api


def fetch_pipeline_item_ids(count: int) -> list[str]:
    """Fetch the first `count` products from the API, across paginated results."""
    if count < 1:
        return []

    client = api()
    total = int(client.system_info()["items"])
    requested = min(int(count), total)
    item_ids: list[str] = []
    offset = 0

    while len(item_ids) < requested:
        page_size = min(500, requested - len(item_ids))
        page = client.items(limit=page_size, offset=offset)
        rows = page.get("items", [])
        if not rows:
            break
        _remember(rows)
        item_ids.extend(row["item_id"] for row in rows)
        offset += len(rows)

    return item_ids[:requested]
