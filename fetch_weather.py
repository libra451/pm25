# fetch_weather.py
# Open-Meteo(무료, 키 필요 없음)에서 익산의 날씨 자료를 받는다. PC에서 한 번만 실행하면 된다.
#
#   python fetch_weather.py
#
# 받는 것
#   1) data/raw/weather_archive.csv   2017-01-01 ~ 며칠 전까지 실제 날씨 (학습용)
#   2) data/raw/weather_prevruns.csv  2024-01-01 ~ 오늘까지, 그 시각을 1~7일 전에 예보했던 값
#                                      (현실 성능 검증용: "그때 실제로 나왔던 예보")
#   3) 앞으로 7일 예보를 한 번 받아 보며 접속 확인
#
# 날씨 자료 출처: Open-Meteo (open-meteo.com), CC BY 4.0

import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 35.956, 126.957          # 익산 모현동 부근
VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "surface_pressure",
        "cloud_cover", "wind_speed_10m", "wind_direction_10m"]
COMMON = {"latitude": LAT, "longitude": LON, "timezone": "Asia/Seoul", "wind_speed_unit": "ms"}
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)


def get(url, params, what):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=120)
            j = r.json()
            if r.status_code == 200 and not j.get("error"):
                return j
            print(f"  ! {what}: {j.get('reason', r.text[:200])}")
            if r.status_code == 429:          # 너무 자주 요청함
                time.sleep(60)
                continue
            return None
        except Exception as e:
            print(f"  ! {what}: {e} (다시 시도 {attempt + 1}/4)")
            time.sleep(5)
    return None


def chunks(start, end, days):
    s = start
    while s <= end:
        e = min(s + timedelta(days=days - 1), end)
        yield s, e
        s = e + timedelta(days=1)


# ---------------------------------------------------------------
# 1) 과거 실제 날씨
# ---------------------------------------------------------------
print("[1] 과거 실제 날씨 (2017 ~)")
end_arch = date.today() - timedelta(days=6)
parts = []
for s, e in chunks(date(2017, 1, 1), end_arch, 366):
    j = get("https://archive-api.open-meteo.com/v1/archive",
            {**COMMON, "start_date": s, "end_date": e, "hourly": ",".join(VARS)}, f"과거 {s}~{e}")
    if j is None:
        sys.exit("과거 날씨를 받지 못했습니다. 위 메시지를 보내 주세요.")
    parts.append(pd.DataFrame(j["hourly"]))
    print(f"  {s} ~ {e}  {len(parts[-1])}시간")
    time.sleep(1)
arch = pd.concat(parts).drop_duplicates("time")
arch.to_csv(OUT / "weather_archive.csv", index=False, encoding="utf-8-sig")
print(f"  저장: {OUT / 'weather_archive.csv'}  {len(arch):,}행  빈 값 {arch[VARS].isna().mean().mean() * 100:.1f}%")

# ---------------------------------------------------------------
# 2) 1~7일 전에 나왔던 예보
# ---------------------------------------------------------------
print("\n[2] 그때 실제로 나왔던 예보 (2024-01 ~)")
pvars = [f"{v}_previous_day{k}" for v in VARS for k in range(1, 8)]
parts = []
for s, e in chunks(date(2024, 1, 1), date.today() + timedelta(days=8), 92):   # 앞으로 8일까지: 최근 기준일 다시 내 보기용
    j = get("https://previous-runs-api.open-meteo.com/v1/forecast",
            {**COMMON, "start_date": s, "end_date": e, "hourly": ",".join(pvars)}, f"예보 {s}~{e}")
    if j is None:
        print("  이 구간은 건너뜁니다")
        continue
    parts.append(pd.DataFrame(j["hourly"]))
    print(f"  {s} ~ {e}  {len(parts[-1])}시간")
    time.sleep(1)
if not parts:
    sys.exit("지난 예보를 하나도 받지 못했습니다. 위 메시지를 보내 주세요.")
prev = pd.concat(parts).drop_duplicates("time")
prev.to_csv(OUT / "weather_prevruns.csv", index=False, encoding="utf-8-sig")
miss = prev[pvars].isna().mean()
print(f"  저장: {OUT / 'weather_prevruns.csv'}  {len(prev):,}행")
for k in range(1, 8):
    cols = [c for c in pvars if c.endswith(f"day{k}")]
    print(f"    {k}일 전 예보 빈 값 {miss[cols].mean() * 100:.1f}%")

# ---------------------------------------------------------------
# 3) 앞으로 7일 예보 (매일 예보할 때 쓰는 것과 같은 요청)
# ---------------------------------------------------------------
print("\n[3] 앞으로 7일 예보 접속 확인")
j = get("https://api.open-meteo.com/v1/forecast",
        {**COMMON, "hourly": ",".join(VARS), "forecast_days": 8}, "앞으로 7일")
if j is None:
    sys.exit("앞으로 7일 예보를 받지 못했습니다. 위 메시지를 보내 주세요.")
fc = pd.DataFrame(j["hourly"])
print(f"  {fc['time'].min()} ~ {fc['time'].max()}  {len(fc)}시간  OK")
print("\n완료. Claude에게 '받았어'라고 알려 주세요.")
