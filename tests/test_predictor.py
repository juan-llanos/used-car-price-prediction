import json
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from predictor import (FEATURE_ORDER, MODELS_DIR, SNAPSHOT_YEAR, TEST_METRICS, VEHICLES, build_features, explain,
                       load_model, models_by_brand, original_feature, predict_price)

BASE = dict(model_year=2018, mileage_km=60_000, brand="Mazda", model="3")


# --- feature construction (same rules as notebook 03) ---

def test_columns_match_training_order():
    assert list(build_features(**BASE).columns) == FEATURE_ORDER


def test_age_and_km_per_year():
    row = build_features(**BASE, snapshot_year=2026).iloc[0]
    assert row["age"] == 8
    assert row["km_per_year"] == 7_500


def test_next_year_model_has_age_zero_and_divides_by_one():
    row = build_features(**{**BASE, "model_year": 2027, "mileage_km": 3_000}, snapshot_year=2026).iloc[0]
    assert row["age"] == 0
    assert row["km_per_year"] == 3_000


def test_brand_model_joins_brand_and_model():
    assert build_features(**{**BASE, "brand": "Alfa Romeo", "model": "Giulietta"}).iloc[0]["brand_model"] == "Alfa Romeo Giulietta"


@pytest.mark.parametrize("engine_cc", [None, 0])
def test_unknown_engine_size_becomes_missing(engine_cc):
    assert math.isnan(build_features(**BASE, engine_cc=engine_cc).iloc[0]["engine_cc"])


def test_negative_mileage_is_rejected():
    with pytest.raises(ValueError):
        build_features(**{**BASE, "mileage_km": -1})


def test_flags_are_booleans():
    row = build_features(**BASE, warranty=1, financing=0).iloc[0]
    assert row["warranty"] is np.True_ or row["warranty"] is True
    assert not row["financing"]


# --- mapping transformed columns back to inputs ---

@pytest.mark.parametrize("name, expected", [
    ("numeric__age", "age"),
    ("numeric__km_per_year", "km_per_year"),
    ("numeric__missingindicator_engine_cc", "engine_cc"),
    ("onehot__brand_Alfa Romeo", "brand"),
    ("onehot__brand_infrequent_sklearn", "brand"),
    ("onehot__body_type_enduro / cross", "body_type"),
    ("target__brand_model", "brand_model"),
])
def test_original_feature(name, expected):
    assert original_feature(name, FEATURE_ORDER) == expected


# --- trained models (skipped if models/ is not present) ---

needs_models = pytest.mark.skipif(not (MODELS_DIR / "cars_best_model.joblib").exists(), reason="trained models not found")


@pytest.fixture(scope="module")
def cars():
    return load_model("cars")


@needs_models
def test_longest_brand_wins(cars):
    catalog = models_by_brand(cars)
    assert "Giulietta" in catalog["Alfa Romeo"]
    assert not any(m.startswith("BESTUNE") for m in catalog.get("FAW", []))


@needs_models
def test_prediction_is_a_plausible_price(cars):
    price = predict_price(cars, build_features(**BASE))
    assert 10e6 < price < 500e6


@needs_models
def test_older_car_is_cheaper(cars):
    newer = predict_price(cars, build_features(**BASE))
    older = predict_price(cars, build_features(**{**BASE, "model_year": 2008, "mileage_km": 160_000}))
    assert older < newer


@needs_models
def test_contributions_add_up_to_prediction(cars):
    features = build_features(**BASE)
    baseline, contrib = explain(cars, features)
    assert list(contrib.index) == FEATURE_ORDER
    assert math.isclose(baseline + contrib.sum(), math.log(predict_price(cars, features)), rel_tol=1e-6)


# --- constants copied from the notebooks must not drift (need data/processed/, which is not versioned,
#     so they run on the author's machine and are skipped in CI and on a fresh clone) ---

PROCESSED_DIR = MODELS_DIR.parent / "data" / "processed"
needs_processed = pytest.mark.skipif(
    not (PROCESSED_DIR / "feature_spec.json").exists() or not (MODELS_DIR / "cars_best_model.joblib").exists(),
    reason="processed data or trained models not found")


@pytest.fixture(scope="module")
def spec():
    return json.loads((PROCESSED_DIR / "feature_spec.json").read_text(encoding="utf-8"))


@needs_processed
def test_snapshot_year_matches_feature_spec(spec):
    assert SNAPSHOT_YEAR == spec["snapshot_year"]


@needs_processed
def test_feature_order_matches_feature_spec(spec):
    assert FEATURE_ORDER == [c for group in spec["features"].values() for c in group]


@needs_processed
@pytest.mark.parametrize("vehicle", VEHICLES)
def test_reported_test_metrics_match_the_saved_model(vehicle, spec):
    """TEST_METRICS is typed by hand from notebook 04; if the models are retrained it has to be updated."""
    test = pd.read_parquet(PROCESSED_DIR / f"{vehicle}_test.parquet")
    X = test[FEATURE_ORDER].copy()
    X[spec["features"]["binary"]] = X[spec["features"]["binary"]].astype(int)
    pred = load_model(vehicle).predict(X)
    ape = np.abs(np.exp(pred) - test["price"]) / test["price"] * 100
    reported = TEST_METRICS[vehicle]
    assert reported["n_test"] == len(test)
    assert reported["mape"] == pytest.approx(ape.mean(), abs=0.05)
    assert reported["median_ape"] == pytest.approx(np.median(ape), abs=0.05)
    assert reported["r2_log"] == pytest.approx(r2_score(test["log_price"], pred), abs=0.0005)
