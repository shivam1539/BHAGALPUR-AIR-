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


st.set_page_config(page_title="Bhagalpur Air", page_icon="🌤️")

# India's daily PM2.5 bands: limit, label, card colour, advice
BANDS = [
    (30, "Good", "#1b7f3b", "Great day to be outdoors."),
    (60, "Satisfactory", "#4d7c0f", "Fine for most people."),
    (90, "Moderately polluted", "#a16207", "Sensitive people should limit long outdoor activity."),
    (120, "Poor", "#c2410c", "Consider a mask and shorter outdoor exercise."),
    (250, "Very poor", "#b91c1c", "Wear a mask and avoid outdoor exercise."),
    (float("inf"), "Severe", "#7f1d1d", "Stay indoors as much as you can."),
]


def card(title, value):
    _, label, colour, advice = next(b for b in BANDS if round(value) <= b[0])
    return f"""<div style="background:{colour};color:white;border-radius:16px;padding:20px;margin-bottom:12px">
<div style="font-size:15px">{title}</div>
<div style="font-size:52px;font-weight:700">{round(value)} <span style="font-size:16px">µg/m³</span></div>
<div style="font-size:20px;font-weight:600">{label}</div>
<div style="font-size:14px">{advice}</div></div>"""


st.title("🌤️ Bhagalpur Air")
st.write("Tomorrow's air quality, predicted with machine learning.")

with st.spinner("Getting data and training the model..."):
    now, tomorrow, history = predict()

left, right = st.columns(2)
left.markdown(card("Today", now), unsafe_allow_html=True)
right.markdown(card("Tomorrow (predicted)", tomorrow), unsafe_allow_html=True)

st.subheader("📈 Last 30 days")
st.area_chart(history.rename("PM2.5"), color="#0ea5e9")

with st.expander("How does it work?"):
    st.write("A Random Forest model uses recent pollution, the month and tomorrow's weather "
             "to predict how much PM2.5 will change.")

st.caption("Data: Open-Meteo. Values are model estimates, not readings from a local sensor.")
