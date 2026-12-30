from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

PLACE = {"latitude": 25.24, "longitude": 86.97, "timezone": "Asia/Kolkata"}
WEATHER = "precipitation_sum,wind_speed_10m_max,temperature_2m_mean"


def get(url, **params):
    r = requests.get(url, params={**PLACE, **params}, timeout=60)
    r.raise_for_status()
    return r.json()


def table(data):
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


@st.cache_data(ttl=3600)
def predict():
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    yesterday = str(today - timedelta(days=1))

    air = get("https://air-quality-api.open-meteo.com/v1/air-quality",
              hourly="pm2_5", start_date="2023-01-01", end_date=str(today))
    daily = table(air["hourly"]).resample("D").mean()

    past = get("https://archive-api.open-meteo.com/v1/archive",
               daily=WEATHER, start_date="2023-01-01", end_date=yesterday)
    ahead = get("https://api.open-meteo.com/v1/forecast",
                daily=WEATHER, forecast_days=2)
    weather = pd.concat([table(past["daily"]), table(ahead["daily"])])

    # Same inputs as model.py: recent pollution + tomorrow's weather
    daily = daily.join(weather.shift(-1))
    daily["yesterday"] = daily["pm2_5"].shift(1)
    daily["week_avg"] = daily["pm2_5"].rolling(7).mean()
    daily["month"] = daily.index.month
    daily["change"] = daily["pm2_5"].shift(-1) - daily["pm2_5"]

    train = daily.dropna()
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=42)
    model.fit(train.drop(columns="change"), train["change"])

    latest = daily.drop(columns="change").iloc[[-1]]
    now = float(latest["pm2_5"].iloc[0])
    tomorrow = now + float(model.predict(latest)[0])
    return now, tomorrow, daily["pm2_5"].tail(30)


st.title("Bhagalpur Air")
st.write("Tomorrow's PM2.5 level, predicted with machine learning.")

with st.spinner("Getting data and training the model..."):
    now, tomorrow, history = predict()

left, right = st.columns(2)
left.metric("Today (µg/m³)", round(now))
right.metric("Tomorrow, predicted (µg/m³)", round(tomorrow))

# India's daily PM2.5 bands
for limit, label in [(30, "Good"), (60, "Satisfactory"), (90, "Moderately polluted"),
                     (120, "Poor"), (250, "Very poor"), (float("inf"), "Severe")]:
    if round(tomorrow) <= limit:
        st.subheader(f"Tomorrow looks: {label}")
        break

st.write("Last 30 days")
st.line_chart(history)
st.caption("Data: Open-Meteo. Values are model estimates, not readings from a local sensor.")
