import requests, pandas, numpy, time

def get_weather(df:pandas.DataFrame, id_cols:list, target_column: str="Arithmetic Mean") -> pandas.DataFrame:
    state_proxy = (
        df.groupby("State Code")
          .agg({"Latitude": "first", "Longitude": "first"})
          .reset_index()
    )

    #debug
    print(len(state_proxy))

    start_date = df["Date Local"].min().strftime("%Y-%m-%d")
    end_date = df["Date Local"].max().strftime("%Y-%m-%d")

    all_weather =[]

    for _, row in state_proxy.iterrows():
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": row["Latitude"],
            "longitude": row["Longitude"],
            "start_date": start_date,
            "end_date": end_date,
            "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_sum",
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "timezone": "auto",
        }

        for attempt in range(4):
            try:
                resp = requests.get(url, params=params, timeout=60)
                resp.raise_for_status()
                break
            except requests.exceptions.HTTPError:
                if resp.status_code == 429 and attempt < 3:
                    wait = (attempt + 1) * 10
                    print(f"  429, waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        
        data = resp.json()
        d = data["daily"]

        weather = pandas.DataFrame({
            "Date Local": pandas.to_datetime(d["time"]),
            "temp_max": d["temperature_2m_max"],
            "temp_min": d["temperature_2m_min"],
            "wind_max": d["wind_speed_10m_max"],
            "precip": d["precipitation_sum"],
        })
        weather["State Code"] = row["State Code"]
        all_weather.append(weather)
        
        time.sleep(3)

    df_weather = pandas.concat(all_weather, ignore_index=True)
    return df_weather

#merging function
def weather_stat_merge(df: pandas.DataFrame, df_weather: pandas.DataFrame, id_cols:list) -> pandas.DataFrame:
     
    #date and station ID merge
    merged = df.merge(df_weather, on=["State Code", "Date Local"], how="left")
    merged["temp_mean"] = (merged["temp_max"] + merged["temp_min"]) / 2
    for col in ["temp_max", "temp_min", "temp_mean", "wind_max", "precip"]:
        merged[f"{col}_lag_1"] = merged.groupby(id_cols, observed=False)[col].shift(1)
    return merged

