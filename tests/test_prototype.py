import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from demo_utils import (
    build_cold_start,
    build_recommendations,
    customer_model_comparison,
    product_associations,
    rank_products,
    relative_scores,
)

PRODUCTS = ["a", "b", "c", "d", "e", "f"]
PRODUCT_NAMES = dict(zip(PRODUCTS, ["A", "B", "C", "D", "E", "F"]))
NAMES = PRODUCT_NAMES.copy()


def test_owned_products_are_masked():
    ranked = rank_products([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], [1, 0, 0, 0, 0, 0], 5)
    assert ranked == [1, 2, 3, 4, 5]
    assert len(ranked) == 5


def test_relative_score_is_not_a_probability():
    ranked = rank_products([2.0, 1.0, 0.5], k=3)
    np.testing.assert_allclose(relative_scores([2.0, 1.0, 0.5], ranked), [100, 50, 25])


def test_explanations_use_real_sample_association():
    ownership = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1], [0, 1, 0]])
    similarity = product_associations(ownership)
    records = build_recommendations(
        [0.2, 0.9, 0.5], [1, 0, 0], "Item-based CF",
        ["a", "b", "c"], PRODUCT_NAMES, similarity, 2,
    )
    assert records[0]["Product"] == "B"
    assert "A" in records[0]["Explanation"]


def test_cold_start_has_five_unmasked_recommendations():
    records = build_cold_start(
        np.array([0.6, 0.5, 0.4, 0.3, 0.2, 0.1]),
        PRODUCTS, PRODUCT_NAMES,
    )
    assert len(records) == 5
    assert records[0]["Product"] == "A"
    assert "development period" in records[0]["Explanation"]


def test_customer_comparison_uses_all_models():
    arrays = {
        "hybrid": np.array([0.6, 0.5, 0.4, 0.3, 0.2, 0.1]),
        "popularity": np.array([0.1, 0.6, 0.5, 0.4, 0.3, 0.2]),
        "cf": np.array([0.2, 0.1, 0.6, 0.5, 0.4, 0.3]),
        "content": np.array([0.3, 0.2, 0.1, 0.6, 0.5, 0.4]),
    }
    table = customer_model_comparison(arrays, np.zeros(6, dtype=bool), PRODUCTS, PRODUCT_NAMES)
    assert len(table) == 4
    assert table.loc[table["Model"] == "Hybrid", "Shared with hybrid"].item() == 5
