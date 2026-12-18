## Next day prediction PM2.5

Beats naive next day baseline using HistGradientBoosting.
Utilized EPA AQS data

MAE -9.5% and RSME -8.4%

## Quick Start

pip install -r requirements.txt
python -m src.train      # train + cache + save
python -m src.evaluate   # score validation set

## Project Structure
src/
|-- featureeng.py
|-- weather.py
|-- pipeline.py
|-- eval.py
train.py
artifacts/
data/raw_data/

## Results
Metric  Naive   Model   Improvement
MAE     2.49    2.26    -9.5%
RMSE    4.31    3.95    -8.4%

## Data
AQS: EPA Air Quality System daily means (PM2.5)
Weather: Open Meteo archive API, proxy stations at state level.