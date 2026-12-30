import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

PLACE = {"latitude": 25.24, "longitude": 86.97, "timezone": "Asia/Kolkata",
         "start_date": "2023-01-01", "end_date": "2026-12-29"}

# 1. Air quality data
data = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality",
                    params={**PLACE, "hourly": "pm2_5"}).json()["hourly"]

# 2. Hourly values to daily averages
df = pd.DataFrame(data)
df["time"] = pd.to_datetime(df["time"])
daily = df.set_index("time").resample("D").mean()

# 3. Weather data
w = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
    **PLACE, "daily": "precipitation_sum,wind_speed_10m_max,temperature_2m_mean",
}).json()["daily"]
weather = pd.DataFrame(w)
weather["time"] = pd.to_datetime(weather["time"])
weather = weather.set_index("time")

# 4. Inputs: recent pollution + tomorrow's weather
daily = daily.join(weather.shift(-1))
daily["yesterday"] = daily["pm2_5"].shift(1)
daily["week_avg"] = daily["pm2_5"].rolling(7).mean()
daily["month"] = daily.index.month
daily["change"] = daily["pm2_5"].shift(-1) - daily["pm2_5"]
daily = daily.dropna()

X = daily.drop(columns="change")
y = daily["change"]

# 5. Train on older days, test on the last 180
model = RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=42)
model.fit(X[:-180], y[:-180])
pred = X["pm2_5"][-180:] + model.predict(X[-180:])
actual = X["pm2_5"][-180:] + y[-180:]

print("Model error:   ", mean_absolute_error(actual, pred))
print("Baseline error:", mean_absolute_error(actual, X["pm2_5"][-180:]))
