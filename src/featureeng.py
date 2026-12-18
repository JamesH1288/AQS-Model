import numpy
import pandas


def get_id_cols(df: pandas.DataFrame) -> list[str]:
  id_cols = [
      c for c in ["State Code", "County Code", "Site Num", "POC"]
      if c in df.columns
  ]
  if not id_cols:
    id_cols = ["Site ID"] if "Site ID" in df.columns else ["Latitude", "Longitude"]
  return id_cols


def features(
    df: pandas.DataFrame, target_column: str = "Arithmetic Mean"
) -> pandas.DataFrame:
  data = df.copy()
  data["Date Local"] = pandas.to_datetime(data["Date Local"])
  id_cols = get_id_cols(data)

  data = data.sort_values(id_cols + ["Date Local"]).reset_index(drop=True)

  data["day_of_week"] = data["Date Local"].dt.dayofweek
  data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
  data["month"] = data["Date Local"].dt.month
  data["doy"] = data["Date Local"].dt.dayofyear
  data["doy_sin"] = numpy.sin(2 * numpy.pi * data["doy"] / 365.25)
  data["doy_cos"] = numpy.cos(2 * numpy.pi * data["doy"] / 365.25)

  grouped = data.groupby(id_cols, observed=False)[target_column]

  #model features
  data["lag_1d"] = grouped.shift(1)
  data["roll_mean_7d"] = grouped.transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
  data["lag_7d"] = data.groupby(id_cols)[target_column].shift(7)
  data["lag_14d"] = data.groupby(id_cols)[target_column].shift(14)
  data["lat"] = data["Latitude"]
  data["long"] = data["Longitude"]
  state_mean = (data.groupby(["State Name", "Date Local"])[target_column].transform("mean"))
  data["spatial_lag"] = state_mean

  return data