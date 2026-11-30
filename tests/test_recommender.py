import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recommender import (
    PRODUCT_COLUMNS, make_pairs, temporal_slices, popularity_scores,
    fit_item_similarity, collaborative_scores, mask_owned, top_k_indices,
    ranking_metrics, row_minmax,
)


def sample_history():
    dates = pd.to_datetime(["2016-01-28", "2016-02-28", "2016-03-28", "2016-04-28"] * 2)
    users = np.repeat([1, 2], 4)
    df = pd.DataFrame({
        "fecha_dato": dates,
        "fecha_alta": pd.Timestamp("2015-01-01"),
        "ncodpers": users,
        "age": 30,
        "antiguedad": 12,
        "renta": 50000.0,
        "sexo": "H",
        "canal_entrada": "KHE",
        "segmento": "02 - PARTICULARES",
        "nomprov": "MADRID",
        "tiprel_1mes": "A",
        "month": pd.Series(dates).dt.month,
        "tenure_months": 12,
        "year_month": pd.Series(dates).dt.strftime("%Y_%m"),
    })
    products = PRODUCT_COLUMNS[:2]
    df[products[0]] = [0, 1, 1, 1, 1, 1, 1, 1]
    df[products[1]] = [0, 0, 1, 1, 0, 0, 0, 1]
    return df.sort_values(["ncodpers", "fecha_dato"]).reset_index(drop=True), products


def test_pair_construction_and_temporal_split():
    df, products = sample_history()
    x, y = make_pairs(df, products)
    assert len(x) == 6
    assert y[products].to_numpy().sum() == 3
    assert np.all(y.to_numpy() >= 0)
    parts = temporal_slices(x, y, "2016-03-28", "2016-04-28")
    assert len(parts["validation"][0]) == 2
    assert len(parts["test"][0]) == 2


def test_similarity_cold_start_and_masking():
    ownership = np.array([[1, 0], [1, 1], [0, 0]], dtype=float)
    sim = fit_item_similarity(ownership)
    assert sim.shape == (2, 2)
    assert sim[0, 0] == 0
    assert np.isclose(sim[0, 1], 1 / np.sqrt(2))
    pop = popularity_scores(pd.DataFrame([[1, 0], [1, 0], [0, 1]], columns=["a", "b"]))
    scores = collaborative_scores(ownership, sim, pop)
    assert np.all(np.isfinite(scores))
    assert scores[2, 0] > scores[2, 1]
    masked = mask_owned(scores, ownership)
    assert np.isneginf(masked[0, 0])
    assert np.isfinite(masked[0, 1])


def test_ranking_metrics_and_normalisation():
    labels = pd.DataFrame([[1, 0, 0], [0, 1, 0]])
    scores = np.array([[0.9, 0.2, 0.1], [0.1, 0.8, 0.2]])
    ownership = np.zeros((2, 3))
    metrics = ranking_metrics(scores, ownership, labels, ["a", "b", "c"], k=2)
    assert metrics["Precision@2"] == 0.5
    assert metrics["Recall@2"] == 1.0
    assert metrics["NDCG@2"] == 1.0
    normalised = row_minmax(np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]]))
    assert np.array_equal(normalised[0], [0.0, 0.5, 1.0])
    assert np.array_equal(normalised[1], [0.0, 0.0, 0.0])


def test_top_k_excludes_owned_products():
    scores = np.array([[0.9, 0.8, 0.7]])
    owned = np.array([[1, 0, 0]])
    ranked = top_k_indices(scores, owned, k=2)
    assert ranked.tolist() == [[1, 2]]
