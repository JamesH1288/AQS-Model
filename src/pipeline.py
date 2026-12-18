import joblib
import pandas
from pathlib import Path

from src.featureeng import features, get_id_cols

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

FEATURES_CACHE = ARTIFACTS / "features.parquet"


def get_features(raw_df: pandas.DataFrame, cache_path: Path = FEATURES_CACHE) -> pandas.DataFrame:
    """Load cached features if available, otherwise compute and cache."""
    if cache_path.exists():
        feat_df = pandas.read_parquet(cache_path)
        print(f"Loaded cached features: {len(feat_df)} rows")
        return feat_df

    feat_df = features(raw_df)
    feat_df.to_parquet(cache_path)
    print(f"Computed + cached features: {len(feat_df)} rows")
    return feat_df


def save_model(model, feature_cols: list, target_col: str = "Arithmetic Mean"):
    """Persist the trained model and its metadata."""
    joblib.dump(model, ARTIFACTS / "model.joblib")
    joblib.dump({
        "feature_cols": feature_cols,
        "target_col": target_col,
    }, ARTIFACTS / "model_meta.joblib")
    print(f"Saved model + metadata to {ARTIFACTS}/")


def load_model():
    """Load the saved model and its metadata."""
    model = joblib.load(ARTIFACTS / "model.joblib")
    meta = joblib.load(ARTIFACTS / "model_meta.joblib")
    return model, meta["feature_cols"], meta["target_col"]


def get_weather_cached(feat_df: pandas.DataFrame, id_cols: list, cache_path: Path = Path("data/weather_cache.parquet")) -> pandas.DataFrame:
    """Load weather from cache or fetch and cache."""
    from src.weather import get_weather

    if cache_path.exists():
        weather_df = pandas.read_parquet(cache_path)
        print(f"Loaded cached weather: {len(weather_df)} rows")
        return weather_df

    weather_df = get_weather(feat_df, id_cols)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_parquet(cache_path)
    print(f"Fetched + cached weather: {len(weather_df)} rows")
    return weather_df   