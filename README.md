# 🛰️ Bhagalpur Air

**A web app that forecasts tomorrow's PM2.5 level in Bhagalpur using machine learning.**

🔗 **Live app:** PASTE-YOUR-APP-LINK-HERE

## 🎯 Problem
PM2.5 particles are small enough to reach deep into the lungs. Knowing tomorrow's level in advance helps people plan outdoor activity.

## ✨ Features
- Gauges for today's level and tomorrow's forecast
- Health advice based on India's PM2.5 bands
- 30-day trend chart
- Month-wise pollution comparison

## 🧠 How it works
```mermaid
flowchart LR
    A[Air + weather data] --> B[Daily values with Pandas]
    B --> C[Features]
    C --> D[Random Forest]
    D --> E[Tomorrow's PM2.5]
```
**Inputs:** today's and yesterday's PM2.5, 7-day average, month, and tomorrow's rain, wind speed and temperature.

The model predicts the change in PM2.5 from today to tomorrow.

## 📊 Results (last 180 days of the dataset)
| Method | Mean absolute error (µg/m³) |
|---|---|
| Baseline (tomorrow = today) | 11.69 |
| Random Forest | 9.37 |

About **20% lower error** than the baseline.

## 🛠️ Tech stack
Python, Pandas, scikit-learn, Streamlit, Plotly

## 🚀 Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
To reproduce the test results:
```bash
python model.py
```

## 📁 Files
| File | Purpose |
|---|---|
| `app.py` | The web app |
| `model.py` | Model training and testing |
| `requirements.txt` | Required libraries |

## ⚠️ Limitations
- PM2.5 values are model estimates from Open-Meteo, not local sensor readings.
- Testing used observed weather, while the live app uses forecasts, so real error is likely higher.

## 🔮 Future work
- Compare forecasts with official monitoring station readings
- Test using past weather forecasts
- Try other models

---
Built with AI assistance.
