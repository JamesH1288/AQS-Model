import requests
import io
import pandas
from pathlib import Path
from urllib.parse import urljoin
import zipfile

DIR_DATA= Path("data/raw_data")
DIR_DATA.mkdir(parents=True, exist_ok=True)
BASE="https://aqs.epa.gov/aqsweb/airdata/"

def download_aqs(
    parameter: str = "88101", years: list[int] | None = None
) -> pandas.DataFrame:
  """parameter: '88101' = PM2.5, '44201' = Ozone (8-hr), '42101' = NO2."""
  if years is None:
    years = [2022, 2023, 2024]

  frames = []
  for year in years:
    url = f"{BASE}daily_{parameter}_{year}.zip"
    print(f"Downloading {url} ...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
      csv_name = zf.namelist()[0]
      with zf.open(csv_name) as f:
        df = pandas.read_csv(f, low_memory=False)
    frames.append(df)
    print(f"  {year}: {len(df)} rows")

  df = pandas.concat(frames, ignore_index=True)
  out = DIR_DATA / f"daily_{parameter}.csv"
  df.to_csv(out, index=False)
  print(f"Saved {out} — shape: {df.shape}")
  return df


if __name__ == "__main__":
  df = download_aqs()