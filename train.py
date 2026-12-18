from pathlib import Path
import numpy
import pandas
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.pipeline import get_features, save_model, get_weather_cached, ARTIFACTS   

from src.featureeng import features, get_id_cols
from src.weather import get_weather, weather_stat_merge

from src.pipeline import get_features, save_model, get_weather_cached
from src.weather import weather_stat_merge

def train_next_day_baseline(feat_df: pandas.DataFrame, target_col: str = "Arithmetic Mean") -> HistGradientBoostingRegressor:
  id_cols = get_id_cols(feat_df)
  next_day_col = "target_next_day"

  df = feat_df.sort_values(id_cols + ["Date Local"]).reset_index(drop=True)
  df[next_day_col] = df.groupby(id_cols, observed=False)[target_col].shift(-1)

  next_date = df.groupby(id_cols, observed=False)["Date Local"].shift(-1)
  is_consecutive_day = (next_date - df["Date Local"]).dt.days == 1
  df.loc[~is_consecutive_day, next_day_col] = numpy.nan

  feature_cols = [
      c
      for c in [
          target_col,
          "lat",
          "long",
          "lag_1d",
          "roll_mean_7d",
          "lag_7d",
          "lag_14d",
          "temp_mean_lag_1",
          "wind_max_lag_1",
          "precip_lag_1",
          "spatial_lag",
          "day_of_week",
          "is_weekend",
          "month",
          "doy_sin",
          "doy_cos",
      ]
      if c in df.columns
  ]
  model_df = df.dropna(subset=feature_cols + [next_day_col]).copy()

  train_df = model_df[model_df["Date Local"] < "2024-01-01"]
  val_df = model_df[model_df["Date Local"] >= "2024-01-01"]

  print(f"Rows: raw={len(df)}, after dropna={len(model_df)}, train={len(train_df)}, val={len(val_df)}")   


  X_train, y_train = train_df[feature_cols], train_df[next_day_col]
  X_val, y_val = val_df[feature_cols], val_df[next_day_col]

  naive_preds = val_df[target_col]
  print(
      f"Naive next-day — MAE: {mean_absolute_error(y_val, naive_preds):.3f}, "
      f"RMSE: {root_mean_squared_error(y_val, naive_preds):.3f}"
  )

  model = HistGradientBoostingRegressor(random_state=42)
  model.fit(X_train, y_train)
  preds = model.predict(X_val)
  print(
      f"HGBR next-day — MAE: {mean_absolute_error(y_val, preds):.3f}, "
      f"RMSE: {root_mean_squared_error(y_val, preds):.3f}"
  )
  return model, feature_cols


if __name__ == "__main__":
    raw_path = Path("data/raw_data/daily_88101.csv")
    raw_df = pandas.read_csv(raw_path, low_memory=False)
    feat_df=features(raw_df)
    id_cols = get_id_cols(feat_df)

    import json
    cache = "data/weather_cache.parquet"
    try: weather_df = pandas.read_parquet(cache)
    except FileNotFoundError:
        weather_df = get_weather(feat_df, id_cols)
        weather_df.to_parquet(cache)

    feat_df = weather_stat_merge(feat_df, weather_df, id_cols)
    feat_df.to_parquet(ARTIFACTS / "features.parquet")
    aqs_model, feature_cols = train_next_day_baseline(feat_df)

    save_model(aqs_model, feature_cols)

