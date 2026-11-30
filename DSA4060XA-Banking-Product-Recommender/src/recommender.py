"""Reusable code for the Santander banking product recommender."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Product flags supplied in the original Santander file.
PRODUCT_COLUMNS = [
    "ind_ahor_fin_ult1", "ind_aval_fin_ult1", "ind_cco_fin_ult1",
    "ind_cder_fin_ult1", "ind_cno_fin_ult1", "ind_ctju_fin_ult1",
    "ind_ctma_fin_ult1", "ind_ctop_fin_ult1", "ind_ctpp_fin_ult1",
    "ind_deco_fin_ult1", "ind_dela_fin_ult1", "ind_deme_fin_ult1",
    "ind_ecue_fin_ult1", "ind_fond_fin_ult1", "ind_hip_fin_ult1",
    "ind_nom_pens_ult1", "ind_nomina_ult1", "ind_plan_fin_ult1",
    "ind_pres_fin_ult1", "ind_reca_fin_ult1", "ind_recibo_ult1",
    "ind_tjcr_fin_ult1", "ind_valo_fin_ult1", "ind_viv_fin_ult1",
]

PRODUCT_NAMES = {
    "ind_ahor_fin_ult1": "Savings account",
    "ind_aval_fin_ult1": "Guarantees",
    "ind_cco_fin_ult1": "Current account",
    "ind_cder_fin_ult1": "Derivada account",
    "ind_cno_fin_ult1": "Payroll account",
    "ind_ctju_fin_ult1": "Junior account",
    "ind_ctma_fin_ult1": "Mas particular account",
    "ind_ctop_fin_ult1": "Particular account",
    "ind_ctpp_fin_ult1": "Particular plus account",
    "ind_deco_fin_ult1": "Short-term deposits",
    "ind_dela_fin_ult1": "Long-term deposits",
    "ind_deme_fin_ult1": "Medium-term deposits",
    "ind_ecue_fin_ult1": "E-account",
    "ind_fond_fin_ult1": "Funds",
    "ind_hip_fin_ult1": "Mortgage",
    "ind_nom_pens_ult1": "Pensions",
    "ind_nomina_ult1": "Payroll",
    "ind_plan_fin_ult1": "Tax plan",
    "ind_pres_fin_ult1": "Loans",
    "ind_reca_fin_ult1": "Tax account",
    "ind_recibo_ult1": "Direct debit",
    "ind_tjcr_fin_ult1": "Credit card",
    "ind_valo_fin_ult1": "Securities",
    "ind_viv_fin_ult1": "Home account",
}

# These products have no owners in the filtered, complete-history sample.
EMPTY_IN_FILTERED_SAMPLE = [
    "ind_ahor_fin_ult1", "ind_aval_fin_ult1", "ind_cder_fin_ult1",
    "ind_ctju_fin_ult1", "ind_deco_fin_ult1", "ind_deme_fin_ult1",
    "ind_pres_fin_ult1", "ind_viv_fin_ult1",
]


def clean_snapshots(raw, complete_history=True, remove_empty_products=True):
    """Clean monthly snapshots without using future product labels."""
    # Convert the main date and numeric fields before filtering.
    df = raw.copy()
    df["fecha_dato"] = pd.to_datetime(df["fecha_dato"])
    df["fecha_alta"] = pd.to_datetime(df["fecha_alta"], errors="coerce")
    df["ncodpers"] = pd.to_numeric(df["ncodpers"], errors="raise").astype("int64")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["antiguedad"] = pd.to_numeric(df["antiguedad"], errors="coerce")
    df["renta"] = pd.to_numeric(df["renta"], errors="coerce")
    df["ind_actividad_cliente"] = pd.to_numeric(
        df["ind_actividad_cliente"], errors="coerce"
    )

    # Keep one record per customer and month.
    before = len(df)
    df = df.drop_duplicates(["fecha_dato", "ncodpers"], keep="last")
    duplicate_rows = before - len(df)
    df = df[
        (df["pais_residencia"] == "ES")
        & (df["ind_actividad_cliente"] == 1)
    ].copy()

    # A complete history is needed for consistent consecutive-month pairs.
    if complete_history:
        expected_months = sorted(df["fecha_dato"].unique())
        counts = df.groupby("ncodpers")["fecha_dato"].nunique()
        keep_ids = counts[counts == len(expected_months)].index
        df = df[df["ncodpers"].isin(keep_ids)].copy()

    # These four fields define important customer groups. Rows missing them are removed.
    df = df.dropna(subset=["sexo", "canal_entrada", "segmento", "nomprov"]).copy()
    for col in PRODUCT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(0, 1)

    products = PRODUCT_COLUMNS.copy()
    if remove_empty_products:
        products = [p for p in products if p not in EMPTY_IN_FILTERED_SAMPLE]
        # Also remove a product if it is unused in the actual filtered data.
        unused = [p for p in products if df[p].sum() == 0]
        products = [p for p in products if p not in unused]

    # Fill the remaining fields with their most common value.
    categorical = ["sexo", "canal_entrada", "segmento", "nomprov", "tiprel_1mes"]
    for col in categorical:
        df[col] = df[col].astype("object")
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode(dropna=True).iloc[0])
    for col in ["age", "antiguedad", "renta"]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode(dropna=True).iloc[0])

    if complete_history:
        counts = df.groupby("ncodpers")["fecha_dato"].nunique()
        keep_ids = counts[counts == len(expected_months)].index
        df = df[df["ncodpers"].isin(keep_ids)].copy()
    df = df[df["age"].between(18, 100)].copy()

    # Derive calendar and tenure features used by the logistic models.
    df["month"] = df["fecha_dato"].dt.month.astype("int64")
    df["tenure_months"] = (
        (df["fecha_dato"].dt.year - df["fecha_alta"].dt.year) * 12
        + df["fecha_dato"].dt.month - df["fecha_alta"].dt.month
    ).clip(lower=0).fillna(0)
    df["year_month"] = df["fecha_dato"].dt.strftime("%Y_%m")

    keep = [
        "fecha_dato", "fecha_alta", "ncodpers", "age", "antiguedad",
        "renta", "sexo", "canal_entrada", "segmento", "nomprov",
        "tiprel_1mes", "month", "tenure_months", "year_month",
    ] + products
    df = df[keep].sort_values(["ncodpers", "fecha_dato"]).reset_index(drop=True)
    df.attrs["duplicate_rows_removed"] = int(duplicate_rows)
    return df, products


def make_pairs(snapshots, products):
    """Use month t-1 features to predict products newly added in month t."""
    # Shift ownership within each customer to obtain month t-1.
    previous = snapshots.groupby("ncodpers", sort=False)[products].shift(1)
    previous_date = snapshots.groupby("ncodpers", sort=False)["fecha_dato"].shift(1)
    month_gap = (
        (snapshots["fecha_dato"].dt.year - previous_date.dt.year) * 12
        + snapshots["fecha_dato"].dt.month - previous_date.dt.month
    )
    valid = previous_date.notna() & (month_gap == 1)

    features = snapshots.copy()
    features[products] = previous
    features["target_month"] = snapshots["fecha_dato"]
    # An addition is present now but absent in the previous month.
    labels = (
        snapshots[products].to_numpy(dtype=np.int8)
        - previous[products].to_numpy(dtype=float)
    )
    labels = pd.DataFrame(
        np.maximum(labels, 0), columns=products, index=snapshots.index
    ).fillna(0).astype(np.int8)
    features = features.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)
    return features, labels


def temporal_slices(features, labels, validation_month="2016-04-28", test_month="2016-05-28"):
    # Split by target month so future records cannot enter training.
    validation_month = pd.Timestamp(validation_month)
    test_month = pd.Timestamp(test_month)
    train = features["target_month"] < validation_month
    validation = features["target_month"] == validation_month
    test = features["target_month"] == test_month
    if min(train.sum(), validation.sum(), test.sum()) == 0:
        raise ValueError("A temporal split is empty. Check the available target months.")
    return {
        "train": (features.loc[train].reset_index(drop=True), labels.loc[train].reset_index(drop=True)),
        "validation": (features.loc[validation].reset_index(drop=True), labels.loc[validation].reset_index(drop=True)),
        "test": (features.loc[test].reset_index(drop=True), labels.loc[test].reset_index(drop=True)),
        "development": (features.loc[train | validation].reset_index(drop=True), labels.loc[train | validation].reset_index(drop=True)),
    }


def popularity_scores(labels):
    # Normalise addition counts into a product score vector.
    scores = labels.sum(axis=0).to_numpy(dtype=float)
    return scores / max(scores.sum(), 1.0)


def fit_item_similarity(ownership):
    """Fit cosine item similarity from binary product ownership."""
    # Cosine similarity is based on product co-ownership.
    x = sparse.csr_matrix(np.nan_to_num(ownership, nan=0.0), dtype=np.float64)
    cooccurrence = (x.T @ x).toarray()
    norms = np.sqrt(np.diag(cooccurrence))
    denominator = np.outer(norms, norms)
    similarity = np.divide(
        cooccurrence, denominator, out=np.zeros_like(cooccurrence), where=denominator > 0
    )
    np.fill_diagonal(similarity, 0.0)
    return similarity


def collaborative_scores(ownership, similarity, popularity):
    # Add similarities from the products each customer already owns.
    owned = np.nan_to_num(ownership, nan=0.0)
    scores = owned @ similarity
    # Popularity supplies scores when a customer owns no product.
    empty = owned.sum(axis=1) == 0
    if empty.any():
        scores[empty] = popularity
    return scores + popularity[None, :] * 1e-6


def row_minmax(scores):
    # Scale each customer's scores before blending the models.
    scores = np.asarray(scores, dtype=float)
    low = scores.min(axis=1, keepdims=True)
    high = scores.max(axis=1, keepdims=True)
    return np.divide(scores - low, high - low, out=np.zeros_like(scores), where=(high - low) > 0)


def make_preprocessor(products):
    # Process numeric, categorical, and ownership features separately.
    numeric = ["age", "antiguedad", "renta", "tenure_months", "month"]
    categorical = ["sexo", "canal_entrada", "segmento", "nomprov", "tiprel_1mes"]
    numeric_pipe = Pipeline([("scale", StandardScaler())])
    categorical_pipe = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20))
    ])
    product_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=0))])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
        ("products", product_pipe, products),
    ])


class ContentModel:
    """One binary model per product, trained only on customers eligible to add it."""
    def __init__(self, products, c=0.5, random_state=42):
        self.products = list(products)
        self.c = c
        self.random_state = random_state
        self.preprocessor = make_preprocessor(products)
        self.models = {}
        self.constants = {}

    def fit(self, features, labels):
        x = self.preprocessor.fit_transform(features)
        for j, product in enumerate(self.products):
            # Only customers who do not own the product can add it.
            eligible = features[product].fillna(0).to_numpy() == 0
            y = labels[product].to_numpy()[eligible]
            x_eligible = x[eligible]
            # Store a constant if the training labels have only one class.
            if len(np.unique(y)) < 2:
                self.constants[product] = float(y[0]) if len(y) else 0.0
                continue
            model = LogisticRegression(
                C=self.c, class_weight="balanced", solver="liblinear",
                max_iter=300, random_state=self.random_state,
            )
            model.fit(x_eligible, y)
            self.models[product] = model
        return self

    def predict_proba(self, features):
        x = self.preprocessor.transform(features)
        output = np.zeros((len(features), len(self.products)), dtype=float)
        for j, product in enumerate(self.products):
            if product in self.models:
                output[:, j] = self.models[product].predict_proba(x)[:, 1]
            else:
                output[:, j] = self.constants.get(product, 0.0)
        return output


def mask_owned(scores, ownership):
    # Negative infinity removes owned products from the ranked lists.
    masked = np.array(scores, dtype=float, copy=True)
    owned = np.nan_to_num(ownership, nan=0.0) > 0
    masked[owned] = -np.inf
    return masked


def top_k_indices(scores, ownership, k=5):
    masked = mask_owned(scores, ownership)
    # Stable sorting gives reproducible results when scores tie.
    order = np.argsort(-masked, axis=1, kind="stable")
    return order[:, :k]


def ranking_metrics(scores, ownership, labels, products, k=5):
    y = np.asarray(labels)
    # Recall is defined only for customers with at least one addition.
    positive_users = y.sum(axis=1) > 0
    if not positive_users.any():
        raise ValueError("No users with new products are available for evaluation.")
    y = y[positive_users]
    ranked = top_k_indices(scores[positive_users], np.asarray(ownership)[positive_users], k)
    precision, recall, ndcg, average_precision = [], [], [], []
    for i, row in enumerate(ranked):
        relevant = y[i]
        hits = relevant[row]
        n_relevant = relevant.sum()
        precision.append(hits.sum() / k)
        recall.append(hits.sum() / n_relevant)
        discounts = 1.0 / np.log2(np.arange(2, k + 2))
        dcg = np.sum(hits * discounts)
        ideal_hits = np.ones(min(int(n_relevant), k))
        idcg = np.sum(ideal_hits * discounts[:len(ideal_hits)])
        ndcg.append(dcg / idcg if idcg else 0.0)
        running = np.cumsum(hits) / np.arange(1, k + 1)
        average_precision.append((running * hits).sum() / min(n_relevant, k))
    return {
        f"Precision@{k}": float(np.mean(precision)),
        f"Recall@{k}": float(np.mean(recall)),
        f"NDCG@{k}": float(np.mean(ndcg)),
        f"MAP@{k}": float(np.mean(average_precision)),
        "evaluated_users": int(positive_users.sum()),
    }


def beyond_accuracy_metrics(scores, ownership, labels, products, similarity, popularity, k=5):
    y = np.asarray(labels)
    positive_users = y.sum(axis=1) > 0
    ranked = top_k_indices(scores[positive_users], np.asarray(ownership)[positive_users], k)
    diversity = []
    for row in ranked:
        pairs = [
            1.0 - similarity[a, b]
            for pos, a in enumerate(row) for b in row[pos + 1:]
        ]
        diversity.append(np.mean(pairs) if pairs else 0.0)
    # Less common products receive higher novelty scores.
    novelty_scores = -np.log2(np.clip(popularity, 1e-12, 1.0))
    return {
        "Coverage": float(len(np.unique(ranked)) / len(products)),
        "Diversity": float(np.mean(diversity)),
        "Novelty": float(np.mean(novelty_scores[ranked])),
        "Popularity share": float(np.mean(popularity[ranked])),
    }


def evaluate_model(name, scores, features, labels, products, similarity, popularity, k=5):
    result = {"Model": name}
    result.update(ranking_metrics(scores, features[products].to_numpy(), labels.to_numpy(), products, k))
    result.update(beyond_accuracy_metrics(
        scores, features[products].to_numpy(), labels.to_numpy(), products,
        similarity, popularity, k,
    ))
    return result


def recommendations_for_user(user_id, features, score_matrix, products, k=5, similarity=None):
    matches = np.flatnonzero(features["ncodpers"].to_numpy() == user_id)
    if len(matches) == 0:
        raise KeyError(f"Customer {user_id} is not in this feature set.")
    row = matches[0]
    ranked = top_k_indices(score_matrix[row:row + 1], features[products].iloc[row:row + 1].to_numpy(), k)[0]
    records = []
    owned = features[products].iloc[row].fillna(0).to_numpy() > 0
    for rank, j in enumerate(ranked, 1):
        reason = "Customers with similar profiles often added this product."
        if similarity is not None and owned.any():
            links = similarity[j].copy()
            links[~owned] = 0
            source = int(np.argmax(links))
            if links[source] > 0:
                reason = f"Associated with the customer's {PRODUCT_NAMES[products[source]].lower()}."
        records.append({
            "Rank": rank,
            "Product code": products[j],
            "Product": PRODUCT_NAMES.get(products[j], products[j]),
            "Score": float(score_matrix[row, j]),
            "Explanation": reason,
        })
    return pd.DataFrame(records)
