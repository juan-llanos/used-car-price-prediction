"""Model logic for the price app, kept apart from the Streamlit interface so it can be tested.

The features are rebuilt exactly as in notebook 03 (age, mileage per year, brand_model),
and the trained pipelines from notebook 04 do the rest of the preprocessing.
"""

import os
from pathlib import Path

# joblib prints a traceback when it can't count physical cores on some Windows setups;
# an explicit core count makes it skip that check
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))

import joblib
import numpy as np
import pandas as pd

SNAPSHOT_YEAR = 2026  # year the listings were collected (notebook 03)
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
VEHICLES = ("cars", "motorcycles")

# Test-set accuracy from notebook 04, shown next to each estimate. Typed by hand because the app is
# deployed without data/processed/; tests/test_predictor.py recomputes it locally to catch drift
# after retraining. The same tests check SNAPSHOT_YEAR and the feature lists against feature_spec.json.
TEST_METRICS = {
    "cars": {"median_ape": 6.6, "mape": 10.0, "r2_log": 0.956, "n_test": 6561},
    "motorcycles": {"median_ape": 11.3, "mape": 17.0, "r2_log": 0.937, "n_test": 486},
}

NUMERIC = ["age", "mileage_km", "km_per_year", "engine_cc"]
BINARY = ["armored", "single_owner", "full_equipment", "warranty", "financing"]
ONEHOT = ["source", "brand", "transmission", "fuel", "seller_type", "department", "body_type"]
FEATURE_ORDER = NUMERIC + BINARY + ONEHOT + ["brand_model"]


def load_model(vehicle, models_dir=MODELS_DIR):
    return joblib.load(Path(models_dir) / f"{vehicle}_best_model.joblib")


def _preprocessor(pipe):
    return pipe.named_steps["prep"]


def category_options(pipe):
    """Values the model saw in training for each one-hot column."""
    encoder = _preprocessor(pipe).named_transformers_["onehot"]
    return {col: [str(v) for v in cats] for col, cats in zip(encoder.feature_names_in_, encoder.categories_)}


def models_by_brand(pipe):
    """Map each brand to the model names seen in training, using the target encoder's categories.

    brand_model is "brand + space + model". Brands can contain spaces ("Alfa Romeo") or be a prefix
    of another brand ("FAW" and "FAW BESTUNE"), so each combination goes to the longest matching brand.
    """
    brands = sorted(category_options(pipe)["brand"], key=len, reverse=True)
    encoder = _preprocessor(pipe).named_transformers_["target"].named_steps["targetencoder"]
    result = {brand: [] for brand in brands}
    for combo in encoder.categories_[0]:
        combo = str(combo)
        for brand in brands:
            if combo.startswith(brand + " "):
                result[brand].append(combo[len(brand) + 1:])
                break
    return {brand: sorted(models, key=str.lower) for brand, models in sorted(result.items(), key=lambda kv: kv[0].lower())}


def build_features(*, model_year, mileage_km, brand, model, engine_cc=None, armored=False,
                   single_owner=False, full_equipment=False, warranty=False, financing=False,
                   source="carroya", transmission="unknown", fuel="unknown", seller_type="unknown",
                   department="antioquia", body_type="unknown", snapshot_year=SNAPSHOT_YEAR):
    """One-row DataFrame with the 17 features, derived the same way as in notebook 03."""
    if mileage_km is None or mileage_km < 0:
        raise ValueError("mileage_km must be zero or positive")
    age = max(snapshot_year - int(model_year), 0)
    row = {
        "age": age,
        "mileage_km": float(mileage_km),
        "km_per_year": float(mileage_km) / max(age, 1),
        "engine_cc": np.nan if engine_cc in (None, 0) else float(engine_cc),
        "armored": bool(armored),
        "single_owner": bool(single_owner),
        "full_equipment": bool(full_equipment),
        "warranty": bool(warranty),
        "financing": bool(financing),
        "source": source,
        "brand": brand,
        "transmission": transmission,
        "fuel": fuel,
        "seller_type": seller_type,
        "department": department,
        "body_type": body_type,
        "brand_model": f"{brand} {model}",
    }
    return pd.DataFrame([row], columns=FEATURE_ORDER)


def predict_price(pipe, features):
    """Price in pesos. The model predicts log(price), so the result goes back with exp."""
    return float(np.exp(pipe.predict(features)[0]))


def original_feature(transformed_name, columns):
    """Name of the input column behind a transformed column, e.g. 'onehot__brand_Mazda' -> 'brand'."""
    body = transformed_name.split("__", 1)[1]
    if body.startswith("missingindicator_"):
        body = body[len("missingindicator_"):]
    for col in sorted(columns, key=len, reverse=True):
        if body == col or body.startswith(col + "_"):
            return col
    raise KeyError(transformed_name)


def explain(pipe, features):
    """Contribution of each input feature to this prediction, in log units (LightGBM's SHAP values).

    Returns the baseline log-price and a Series of contributions summed back to the 17 inputs,
    so the one-hot columns of a feature count as one. exp(contribution) - 1 reads as a percent effect.
    """
    prep = _preprocessor(pipe)
    transformed = prep.transform(features)
    contrib = pipe.named_steps["model"].predict(transformed, pred_contrib=True)[0]
    names = prep.get_feature_names_out()
    per_column = pd.Series(contrib[:-1], index=[original_feature(n, FEATURE_ORDER) for n in names])
    return float(contrib[-1]), per_column.groupby(level=0).sum().reindex(FEATURE_ORDER)
