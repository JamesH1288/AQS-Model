import pandas
from pathlib import Path
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from src.pipeline import load_model, ARTIFACTS
from src.featureeng import get_id_cols
from src.pipeline import get_features, save_model, get_weather_cached, ARTIFACTS   

def evaluate(start_date="2024-01-01"):
    feat_df = pandas.read_parquet(ARTIFACTS / "features.parquet")
    model, feature_cols, target_col = load_model()
    id_cols = get_id_cols(feat_df)

    df = feat_df.sort_values(id_cols + ["Date Local"]).reset_index(drop=True)
    df["target_next_day"] = df.groupby(id_cols, observed=False)[target_col].shift(-1)
    next_date = df.groupby(id_cols, observed=False)["Date Local"].shift(-1)
    df.loc[(next_date - df["Date Local"]).dt.days != 1, "target_next_day"] = pandas.NA

    ev = df[df["Date Local"] >= start_date].dropna(subset=feature_cols + ["target_next_day"])
    preds = model.predict(ev[feature_cols])

    y, naive = ev["target_next_day"], ev[target_col]
    print(f"Naive  — MAE: {mean_absolute_error(y, naive):.3f}, RMSE: {root_mean_squared_error(y, naive):.3f}")
    print(f"Model  — MAE: {mean_absolute_error(y, preds):.3f}, RMSE: {root_mean_squared_error(y, preds):.3f}")

if __name__ == "__main__":
    evaluate()   