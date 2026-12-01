# weather_feat.py
# Open-Meteo 시간별 날씨 → 하루 단위 특징. 학습(train_week_wx.py)과 매일 예보(predict_week.py)가 같이 쓴다.

import numpy as np
import pandas as pd

VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
        "cloud_cover", "wind_speed_10m", "wind_direction_10m"]
DAY_FEATS = ["temp", "humid", "rain", "pres", "cloud", "wind", "wind_u", "wind_v"]


def daily_weather(hourly, suffix=""):
    """hourly: time 열 + VARS(+suffix) 열. 하루(0~23시)마다 평균/합으로 묶는다.
    바람은 방향이 있으므로 동서(u), 남북(v) 성분으로 나눠 평균한다.
    (u>0 이면 서쪽에서 부는 바람, v>0 이면 남쪽에서 부는 바람)"""
    h = hourly.copy()
    h["time"] = pd.to_datetime(h["time"])
    g = lambda v: h[f"{v}{suffix}"]
    rad = np.deg2rad(g("wind_direction_10m"))
    ws = g("wind_speed_10m")
    d = pd.DataFrame({
        "temp": g("temperature_2m"), "humid": g("relative_humidity_2m"),
        "rain": g("precipitation"), "pres": g("surface_pressure"), "cloud": g("cloud_cover"),
        "wind": ws, "wind_u": -ws * np.sin(rad), "wind_v": -ws * np.cos(rad),
    })
    d["day"] = h["time"].dt.normalize()
    agg = {c: "mean" for c in DAY_FEATS}
    agg["rain"] = "sum"
    out = d.groupby("day").agg(agg)
    cnt = d.groupby("day")["temp"].count()
    out[cnt < 18] = np.nan                     # 하루 중 18시간 미만이면 그날은 비움
    return out[DAY_FEATS]


def prevruns_daily(prev):
    """previous runs 표 → {k: k일 전에 나왔던 예보로 만든 하루 단위 특징}"""
    return {k: daily_weather(prev, f"_previous_day{k}") for k in range(1, 8)}
