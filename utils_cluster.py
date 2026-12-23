"""Fungsi bersama untuk notebook & aplikasi Streamlit (segmentasi produk Sephora).
Dipakai di dua tempat supaya pra-pemrosesan data baru PERSIS sama dengan saat training."""
import ast
import numpy as np
import pandas as pd

NUM_COLS = ["price_usd", "rating", "reviews", "loves_count", "child_count",
            "n_ingredients", "n_highlights", "discount_pct"]
SKEW_COLS = ["price_usd", "reviews", "loves_count", "child_count", "n_ingredients"]  # di-log1p
BIN_COLS = ["limited_edition", "new", "online_only", "out_of_stock", "sephora_exclusive"]


def count_ingredients(x):
    """Jumlah bahan dari kolom `ingredients` (string berisi list)."""
    if pd.isna(x):
        return 0
    try:
        items = ast.literal_eval(x)
        text = ",".join(items) if isinstance(items, (list, tuple)) else str(x)
    except Exception:
        text = str(x)
    return len([t for t in text.split(",") if t.strip()])


def count_highlights(x):
    """Jumlah highlight produk dari kolom `highlights` (string berisi list)."""
    if pd.isna(x):
        return 0
    try:
        items = ast.literal_eval(x)
        return len(items) if isinstance(items, (list, tuple)) else 0
    except Exception:
        return 0


def prepare_raw(df):
    """Turunkan fitur dasar dari kolom mentah product_info.csv (bila belum ada)."""
    d = df.copy()
    if "n_ingredients" not in d:
        d["n_ingredients"] = d["ingredients"].apply(count_ingredients) if "ingredients" in d else np.nan
    if "n_highlights" not in d:
        d["n_highlights"] = d["highlights"].apply(count_highlights) if "highlights" in d else np.nan
    if "discount_pct" not in d:
        if "sale_price_usd" in d and "price_usd" in d:
            disc = (d["price_usd"] - d["sale_price_usd"]) / d["price_usd"] * 100
            d["discount_pct"] = disc.where(d["sale_price_usd"].notna(), 0).clip(lower=0)
        else:
            d["discount_pct"] = 0.0
    return d


def fit_spec(d, rare_frac=0.01):
    """Pelajari parameter pra-pemrosesan dari data training (median, batas winsorizing, kategori)."""
    vc = d["primary_category"].value_counts(normalize=True)
    cats = sorted(vc[vc >= rare_frac].index.tolist()) + ["Other"]
    medians = {"rating": float(d["rating"].median())}
    tmp = d[NUM_COLS].copy()
    tmp["rating"] = tmp["rating"].fillna(medians["rating"])
    tmp = tmp.fillna(0)
    clip = {c: (float(tmp[c].quantile(0.01)), float(tmp[c].quantile(0.99))) for c in NUM_COLS}
    feature_names = NUM_COLS + BIN_COLS + ["cat_" + c for c in cats]
    return {"medians": medians, "clip": clip, "categories": cats, "feature_names": feature_names}


def make_features(d, spec):
    """Imputasi -> winsorizing 1-99% -> log1p (kolom miring) -> one-hot kategori."""
    d = d.copy()
    for c in NUM_COLS:
        if c not in d:
            d[c] = np.nan
    d["rating"] = d["rating"].fillna(spec["medians"]["rating"])
    for c in NUM_COLS:
        d[c] = d[c].astype(float).fillna(0).clip(*spec["clip"][c])
    for c in SKEW_COLS:
        d[c] = np.log1p(d[c])
    for c in BIN_COLS:
        if c not in d:
            d[c] = 0
        d[c] = d[c].fillna(0).astype(int)
    if "primary_category" in d:
        cat = d["primary_category"].where(d["primary_category"].isin(spec["categories"]), "Other")
    else:
        cat = pd.Series("Other", index=d.index)
    for c in spec["categories"]:
        d["cat_" + c] = (cat == c).astype(int)
    return d[spec["feature_names"]]
