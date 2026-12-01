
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


def test_curated_catalogue_items_are_chosen_first():
    from src.config.settings import load_settings

    base = load_settings(load_env=False)
    settings = base.model_copy(update={"data": base.data.model_copy(
        update={"n_items": 14, "item_ids": []})})
    available = [f"FOODS_{d}_{i:03d}" for d in (1, 2, 3) for i in range(1, 800)]
    selected = choose_demo_items(settings, available)
    assert len(selected) == 14
    for curated in ("FOODS_3_090", "FOODS_3_252", "FOODS_3_586"):  # Bananas, Eggs, Tomatoes
        assert curated in selected
