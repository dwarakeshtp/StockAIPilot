
import pandas as pd

from src.config.settings import Settings
from src.db.loader import choose_demo_items


def test_demo_selection_returns_target_count(tmp_path):
    item_ids = [f"ITEM_{i:03d}" for i in range(150)]

    window = pd.DataFrame(
        {
            f"day_{day}": [
                (i % 20) + (i % 5)
                for i in range(150)
            ]
            for day in range(60)
        },
        index=item_ids,
    )

    settings = Settings(
        data={
            "n_items": 100,
            "reference_dir": tmp_path,
            "item_ids": [],
        }
    )

    selected = choose_demo_items(settings, item_ids, window)

    assert len(selected) == 100
    assert len(set(selected)) == 100
    assert set(selected).issubset(set(item_ids))
