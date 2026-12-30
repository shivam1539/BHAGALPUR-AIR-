# Bhagalpur Air

A web app that predicts tomorrow's PM2.5 level in Bhagalpur.

## How it works
A Random Forest model predicts how much PM2.5 will change from today to tomorrow,
using recent pollution, the month, and tomorrow's weather.

## Results (last 180 days of the dataset)
| Method | Mean absolute error (µg/m³) |
|---|---|
| Baseline (tomorrow = today) | 11.69 |
| Random Forest | 9.37 |

The test used the weather that actually occurred. The live app uses a forecast,
so its real error is likely to be higher.

Data: Open-Meteo. PM2.5 values are model estimates, not local sensor readings.

## Run it
    pip install -r requirements.txt
    streamlit run app.py
