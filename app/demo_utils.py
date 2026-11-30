"""Logic used by the Streamlit demonstration."""

from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_KEYS = {
    "Hybrid": "hybrid",
    "Popularity": "popularity",
    "Item-based CF": "cf",
    "Customer-feature model": "content",
}


def rank_products(scores, owned=None, k=5):
    """Return the highest-scoring eligible product indices."""
    values = np.asarray(scores, dtype=float).copy()
    if owned is not None:
        values[np.asarray(owned, dtype=bool)] = -np.inf
    ranked = np.argsort(-values, kind="stable")
    return [int(j) for j in ranked if np.isfinite(values[j])][:k]


def relative_scores(scores, ranked):
    """Express scores as a share of the best eligible score."""
    values = np.asarray(scores, dtype=float)
    selected = values[ranked]
    best = max(float(selected.max()), 1e-12)
    return np.clip(selected / best * 100, 0, 100)


def product_associations(ownership):
    """Calculate cosine associations for short, sample-based explanations."""
    matrix = np.asarray(ownership, dtype=np.int16)
    counts = matrix.T @ matrix
    support = np.diag(counts).astype(float)
    denominator = np.sqrt(np.outer(support, support))
    similarity = np.divide(
        counts,
        denominator,
        out=np.zeros_like(counts, dtype=float),
        where=denominator > 0,
    )
    np.fill_diagonal(similarity, 0.0)
    return similarity


def recommendation_reason(model_label, product_index, owned, similarity, products,
                          product_names, popularity_score):
    """Build a concise reason without presenting the score as suitability."""
    if model_label == "Popularity":
        return f"Accounts for {popularity_score:.1%} of product additions in the development period."

    source = None
    owned_indices = np.flatnonzero(owned)
    if len(owned_indices):
        links = similarity[product_index, owned_indices]
        best = int(np.argmax(links))
        if links[best] > 0:
            source = product_names[products[owned_indices[best]]]

    if model_label == "Item-based CF":
        if source:
            return f"Associated with {source} in the prototype customer sample."
        return "Ranked by product associations in the development period."
    if model_label == "Customer-feature model":
        return "Matches patterns among past adopters with similar customer records."
    if source:
        return f"Combines the customer-record score with an observed link to {source}."
    return "Combines product associations with customer-record patterns."


def build_recommendations(scores, owned, model_label, products, product_names,
                          similarity, k=5):
    """Create a ranked table for one existing customer."""
    ranked = rank_products(scores, owned, k)
    relative = relative_scores(scores, ranked)
    records = []
    for rank, (index, relative_score) in enumerate(zip(ranked, relative), 1):
        code = products[index]
        records.append({
            "Rank": rank,
            "Product": product_names.get(code, code),
            "Product code": code,
            "Score": float(scores[index]),
            "Relative score": float(relative_score),
            "Explanation": recommendation_reason(
                model_label,
                index,
                owned,
                similarity,
                products,
                product_names,
                float(scores[index]),
            ),
        })
    return records


def build_cold_start(popularity_scores, products, product_names, k=5):
    """Use the same ranking path with no customer history."""
    owned = np.zeros(len(products), dtype=bool)
    similarity = np.zeros((len(products), len(products)))
    return build_recommendations(
        popularity_scores,
        owned,
        "Popularity",
        products,
        product_names,
        similarity,
        k,
    )


def customer_model_comparison(score_arrays, owned, products, product_names, k=5):
    """Compare each model's list for the same customer."""
    hybrid = set(rank_products(score_arrays["hybrid"], owned, k))
    rows = []
    for label, key in MODEL_KEYS.items():
        ranked = rank_products(score_arrays[key], owned, k)
        rows.append({
            "Model": label,
            "Top five products": ", ".join(product_names[products[j]] for j in ranked),
            "Shared with hybrid": len(hybrid.intersection(ranked)),
        })
    return pd.DataFrame(rows)
