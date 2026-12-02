# airkorea_api.py
# 공공데이터포털 "한국환경공단_에어코리아_대기오염정보" API로 측정소별 시간 자료를 받아
# 학습 때와 같은 모양(시간별 표)으로 만든다. update_forecast.py, validate_recent.py 가 쓴다.
#
# API 키는 환경변수 AIRKOREA_KEY 에서만 읽는다. 코드나 파일에 적지 않는다.

import os
import sys
import time

import numpy as np
import pandas as pd
import requests

URL = ("http://apis.data.go.kr/B552584/ArpltnInforInqireSvc/"
       "getMsrstnAcctoRltmMesureDnsty")

MAIN = "모현동"
# 열 이름: API에서 시도할 측정소 이름 (앞의 것부터)
NEAR = {
    "pm25_baengnyeong": ["백령도"],
    "pm25_gunsan": ["신풍동(군산)", "신풍동"],
    "pm25_buan": ["부안읍"],
    "pm25_gimje": ["요촌동"],
    "pm25_jeonju": ["팔복동"],
}


def get_key():
    key = os.environ.get("AIRKOREA_KEY")
    if not key:
        sys.exit("환경변수 AIRKOREA_KEY 가 없습니다. 배포방법.md 의 설명대로 등록하세요.")
    return key


def fetch(station, term="MONTH", key=None):
    """측정소 하나의 최근 자료. term: DAILY, MONTH, 3MONTH"""
    key = key or get_key()
    rows, page = [], 1
    while True:
        params = {"serviceKey": key, "returnType": "json", "numOfRows": 1000, "pageNo": page,
                  "stationName": station, "dataTerm": term, "ver": "1.0"}
        r = None
        for attempt in range(3):
            try:
                r = requests.get(URL, params=params, timeout=30)
                break
            except requests.RequestException as e:
                print(f"  {station}: 접속 실패 ({e}), 다시 시도 {attempt + 1}/3")
                time.sleep(2)
        if r is None:
            raise RuntimeError(f"{station}: API 서버에 접속하지 못했습니다")
        try:
            body = r.json()["response"]["body"]
        except Exception:
            raise RuntimeError(f"{station}: 응답을 읽지 못했습니다 (HTTP {r.status_code}) {r.text[:200]}")
        items = body.get("items") or []
        rows += items
        total = int(body.get("totalCount") or 0)
        if len(rows) >= total or not items:
            break
        page += 1
    return pd.DataFrame(rows)


def api_time(s):
    """'2026-11-30 13:00' / '2026-11-29 24:00' → Timestamp"""
    s = str(s).strip()
    if s.endswith("24:00"):
        d = pd.to_datetime(s[:10], errors="coerce")
        return d + pd.Timedelta(days=1) if pd.notna(d) else pd.NaT
    return pd.to_datetime(s, errors="coerce")


def to_hourly(raw):
    """API 응답 표 → 학습 때와 같은 열(pm25, pm10, o3, no2, pm25_missing, hour, dow)"""
    df = pd.DataFrame({"time": raw["dataTime"].map(api_time)})
    for src, dst in [("pm25Value", "pm25"), ("pm10Value", "pm10"),
                     ("o3Value", "o3"), ("no2Value", "no2")]:
        df[dst] = pd.to_numeric(raw[src].replace("-", np.nan), errors="coerce")
    df = df.dropna(subset=["time"]).drop_duplicates("time").set_index("time").sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    df.index.name = "time"
    miss = df["pm25"].isna().astype(int)
    miss10 = df["pm10"].isna().astype(int)
    df = df.ffill().bfill()
    df["pm25_missing"] = miss.values
    df["pm10_missing"] = miss10.values          # PM10 예보의 정답·오늘 칸 계산에 쓴다
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek
    return df


def add_near(main, near_raw):
    """주변 측정소 PM2.5 열을 붙인다. 학습 때와 같은 규칙:
    24시간까지는 직전 값, 그보다 긴 공백은 모현동 값으로 채운다."""
    out = main.copy()
    for col, raw in near_raw.items():
        if raw is None or raw.empty:
            print(f"  ! {col}: 자료가 없어 모현동 값으로 대신합니다")
            out[col] = out["pm25"]
            continue
        s = pd.Series(pd.to_numeric(raw["pm25Value"].replace("-", np.nan), errors="coerce").values,
                      index=raw["dataTime"].map(api_time))
        s = s[~s.index.duplicated()].sort_index().reindex(out.index)
        out[col] = s.ffill(limit=24).fillna(out["pm25"])
    return out


def fetch_all(term="MONTH"):
    """모현동 + 주변 측정소를 받아 하나의 시간별 표로 만든다."""
    key = get_key()
    raw = fetch(MAIN, term, key)
    if raw.empty:
        sys.exit(f"{MAIN} 자료가 없습니다. 키 승인 여부와 측정소 이름을 확인하세요.")
    print(f"[받기] {MAIN} {len(raw)}시간  {raw['dataTime'].min()} ~ {raw['dataTime'].max()}")
    main = to_hourly(raw)
    near_raw = {}
    for col, names in NEAR.items():
        got = None
        for name in names:
            try:
                d = fetch(name, term, key)
            except RuntimeError as e:
                print(f"  {e}")
                continue
            if not d.empty:
                got = d
                print(f"[받기] {name} {len(d)}시간")
                if name != names[0]:
                    print(f"  ! '{names[0]}' 이름으로는 자료가 없어 '{name}' 으로 받았습니다. "
                          f"다른 지역의 같은 이름 측정소일 수 있으니 값이 이상하면 알려 주세요.")
                break
        near_raw[col] = got
    return add_near(main, near_raw), raw


# ---------------------------------------------------------------
# 날씨 예보 (Open-Meteo, 키 필요 없음). 학습 때와 같은 지점·변수·단위.
# ---------------------------------------------------------------
WX_LAT, WX_LON = 35.956, 126.957
WX_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
           "cloud_cover", "wind_speed_10m", "wind_direction_10m"]


def fetch_weather_forecast():
    """오늘 0시부터 8일치 시간별 날씨 예보 (한국 시각)"""
    params = {"latitude": WX_LAT, "longitude": WX_LON, "timezone": "Asia/Seoul",
              "wind_speed_unit": "ms", "hourly": ",".join(WX_VARS), "forecast_days": 8}
    for attempt in range(3):
        try:
            r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=60)
            j = r.json()
            if r.status_code == 200 and not j.get("error"):
                df = pd.DataFrame(j["hourly"])
                print(f"[받기] 날씨 예보 {df['time'].min()} ~ {df['time'].max()}")
                return df
            print(f"  날씨 예보: {j.get('reason', r.text[:200])}")
        except Exception as e:
            print(f"  날씨 예보 접속 실패 ({e}), 다시 시도 {attempt + 1}/3")
        time.sleep(3)
    sys.exit("날씨 예보를 받지 못했습니다.")


def fetch_weather_prevruns(past_days=45):
    """지난 며칠 동안 '그때 1~7일 전에 나왔던' 날씨 예보 (최근 오차 보정용)"""
    hourly = [f"{v}_previous_day{k}" for v in WX_VARS for k in range(1, 8)]
    params = {"latitude": WX_LAT, "longitude": WX_LON, "timezone": "Asia/Seoul",
              "wind_speed_unit": "ms", "hourly": ",".join(hourly),
              "past_days": past_days, "forecast_days": 1}
    for attempt in range(3):
        try:
            r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", params=params, timeout=90)
            j = r.json()
            if r.status_code == 200 and not j.get("error"):
                df = pd.DataFrame(j["hourly"])
                print(f"[받기] 지난 날씨 예보 {df['time'].min()} ~ {df['time'].max()}")
                return df
            print(f"  지난 날씨 예보: {j.get('reason', r.text[:200])}")
        except Exception as e:
            print(f"  지난 날씨 예보 접속 실패 ({e}), 다시 시도 {attempt + 1}/3")
        time.sleep(3)
    print("  ! 지난 날씨 예보를 받지 못해 최근 오차 보정 없이 예보합니다")
    return None


CAMS_POINTS = {"iksan": (35.956, 126.957), "yellowsea": (36.5, 124.5),
               "baengnyeong": (37.9, 124.7), "qingdao": (36.1, 120.4),
               "beijing": (39.9, 116.4), "shanghai": (31.2, 121.5)}


def fetch_cams_forecast(past_days=45, forecast_days=7):
    """CAMS 전 지구 대기질 예보 (지난 며칠 + 앞으로 며칠). 받지 못하면 None"""
    frames = []
    for name, (lat, lon) in CAMS_POINTS.items():
        params = {"latitude": lat, "longitude": lon, "domains": "cams_global", "timezone": "Asia/Seoul",
                  "hourly": "pm2_5,pm10,dust,aerosol_optical_depth",
                  "past_days": past_days, "forecast_days": forecast_days}
        got = None
        for attempt in range(3):
            try:
                r = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=60)
                j = r.json()
                if r.status_code == 200 and not j.get("error"):
                    got = pd.DataFrame(j["hourly"])
                    break
                print(f"  CAMS {name}: {j.get('reason', r.text[:200])}")
            except Exception as e:
                print(f"  CAMS {name} 접속 실패 ({e}), 다시 시도 {attempt + 1}/3")
            time.sleep(3)
        if got is None:
            print("  ! CAMS 예보를 받지 못해 CAMS 없이 예보합니다")
            return None
        got["point"] = name
        frames.append(got)
    out = pd.concat(frames)
    last = out.dropna(subset=["pm2_5"])["time"].max()
    print(f"[받기] CAMS 대기질 예보 {out['time'].min()} ~ {out['time'].max()} (값이 있는 마지막 시각 {last})")
    return out
