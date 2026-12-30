from base64 import b64encode
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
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
    return now, tomorrow, daily["pm2_5"].dropna()


st.set_page_config(page_title="Bhagalpur Air", page_icon="🛰️", layout="wide")

st.markdown("""<style>
.stApp {background: radial-gradient(circle at 20% 0%, #172554, #020617 60%);}
.stApp, .stApp p, .stApp h1, .stApp h3 {color: #e2e8f0;}
.glass {background: rgba(148,163,184,.10); border: 1px solid rgba(125,211,252,.35);
border-radius: 18px; padding: 18px; text-align: center; box-shadow: 0 0 24px rgba(56,189,248,.18);}
</style>""", unsafe_allow_html=True)

# India's daily PM2.5 bands: limit, label, colour, advice
BANDS = [
    (30, "Good", "#22c55e", "Great day to be outdoors."),
    (60, "Satisfactory", "#a3e635", "Fine for most people."),
    (90, "Moderately polluted", "#facc15", "Sensitive people should limit long outdoor activity."),
    (120, "Poor", "#fb923c", "Consider a mask and shorter outdoor exercise."),
    (250, "Very poor", "#f87171", "Wear a mask and avoid outdoor exercise."),
    (float("inf"), "Severe", "#e879f9", "Stay indoors as much as you can."),
]


def band(value):
    return next(b for b in BANDS if round(value) <= b[0])


def skyline():
    towers = "".join(
        f'<rect x="{i * 42}" y="{200 - h}" width="30" height="{h}" fill="#0b1228" stroke="#38bdf8" stroke-opacity=".5"/>'
        for i, h in enumerate([60, 95, 70, 120, 55, 100, 80] * 4))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1170 200">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#1e1b4b"/><stop offset="1" stop-color="#0e7490"/></linearGradient></defs>
<rect width="1170" height="200" fill="url(#g)"/><circle cx="1040" cy="55" r="30" fill="#e0f2fe" opacity=".9"/>
{towers}
<text x="30" y="55" font-family="sans-serif" font-size="40" font-weight="bold" fill="white">BHAGALPUR AIR</text>
<text x="30" y="80" font-family="sans-serif" font-size="16" fill="#a5f3fc">AI forecast for tomorrow's PM2.5</text></svg>"""
    data = b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" style="width:100%;border-radius:18px">'


def style(fig, height):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=30, r=30, t=50, b=20))
    return fig


def gauge(title, value):
    steps, low = [], 0
    for limit, _, colour, _ in BANDS:
        high = min(limit, 300)
        steps.append({"range": [low, high], "color": colour})
        low = high
    return style(go.Figure(go.Indicator(
        mode="gauge+number", value=round(value), title={"text": title},
        gauge={"axis": {"range": [0, 300]}, "steps": steps,
               "bar": {"color": "white", "thickness": 0.25}})), 280)


st.markdown(skyline(), unsafe_allow_html=True)

with st.spinner("Getting data and training the model..."):
    now, tomorrow, history = predict()

for column, title, value in zip(st.columns(2), ["Today", "Tomorrow (predicted)"], [now, tomorrow]):
    _, label, colour, advice = band(value)
    column.plotly_chart(gauge(title, value), theme=None)
    column.markdown(f'<div class="glass"><h3 style="color:{colour}">{label}</h3>{advice}</div>',
                    unsafe_allow_html=True)

st.subheader("📈 Last 30 days")
recent = history.tail(30)
line = go.Figure(go.Scatter(x=recent.index, y=recent, fill="tozeroy", mode="lines+markers",
                            line=dict(color="#22d3ee", width=3, shape="spline")))
st.plotly_chart(style(line, 320), theme=None)

st.subheader("🗓️ Which months are most polluted?")
months = history.groupby(history.index.month).mean()
names = [datetime(2000, m, 1).strftime("%b") for m in months.index]
bars = go.Figure(go.Bar(x=names, y=months, marker=dict(color=months, colorscale="Turbo")))
st.plotly_chart(style(bars, 320), theme=None)

st.subheader("🧠 How it works")
steps = [("🛰️", "Collect", "Air and weather data"), ("🧹", "Clean", "Daily values with Pandas"),
         ("🌲", "Learn", "Random Forest model"), ("🔮", "Predict", "Tomorrow's PM2.5")]
for column, (icon, name, text) in zip(st.columns(4), steps):
    column.markdown(f'<div class="glass"><div style="font-size:40px">{icon}</div><b>{name}</b><br>{text}</div>',
                    unsafe_allow_html=True)

st.caption("Data: Open-Meteo. Values are model estimates, not readings from a local sensor.")
