# fetch_cams.py
# CAMS 전 지구 대기질 예보(Open-Meteo, 키 필요 없음)를 받는다. 국외에서 넘어오는 오염까지 계산된 PM2.5 예보.
#
#   python fetch_cams.py
#   → data/raw/cams.csv  (2022-08 ~ 앞으로 5일, 시간별, 지점 6곳)
#
# 지점: 익산(모현동 부근), 서해 중부, 백령도 앞바다, 칭다오, 베이징, 상하이 (국외 유입 경로)
# 자료 출처: Copernicus Atmosphere Monitoring Service (CAMS), Open-Meteo 경유 (CC BY 4.0)
# 주의: 지난 기간 값은 그때그때 나온 짧은 예보를 이어 붙인 것이라, 실제 3~5일 전 예보보다 정확하다.

import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

POINTS = {"iksan": (35.956, 126.957), "yellowsea": (36.5, 124.5),
          "baengnyeong": (37.9, 124.7), "qingdao": (36.1, 120.4),
          "beijing": (39.9, 116.4), "shanghai": (31.2, 121.5)}
VARS = ["pm2_5", "pm10", "dust", "aerosol_optical_depth"]
URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)


def chunks(start, end, days):
    s = start
    while s <= end:
        e = min(s + timedelta(days=days - 1), end)
        yield s, e
        s = e + timedelta(days=1)


frames = []
for name, (lat, lon) in POINTS.items():
    print(f"[{name}] {lat}, {lon}")
    for s, e in chunks(date(2022, 8, 1), date.today() + timedelta(days=4), 92):
        params = {"latitude": lat, "longitude": lon, "hourly": ",".join(VARS), "domains": "cams_global",
                  "timezone": "Asia/Seoul", "start_date": s, "end_date": e}
        j = None
        for attempt in range(4):
            try:
                r = requests.get(URL, params=params, timeout=120)
                j = r.json()
                if r.status_code == 200 and not j.get("error"):
                    break
                print(f"  ! {s}~{e}: {j.get('reason', r.text[:200])}")
                if r.status_code == 429:
                    time.sleep(60)
                    continue
                j = None
                break
            except Exception as ex:
                print(f"  ! {s}~{e}: {ex} (다시 시도 {attempt + 1}/4)")
                time.sleep(5)
        if j is None:
            continue
        df = pd.DataFrame(j["hourly"])
        df["point"] = name
        frames.append(df)
        print(f"  {s} ~ {e}  {len(df)}시간  PM2.5 빈 값 {df['pm2_5'].isna().mean() * 100:.0f}%")
        time.sleep(1)

if not frames:
    sys.exit("하나도 받지 못했습니다. 위 메시지를 보내 주세요.")
out = pd.concat(frames).drop_duplicates(["point", "time"])
out.to_csv(OUT / "cams.csv", index=False, encoding="utf-8-sig")
print(f"\n저장: {OUT / 'cams.csv'}  {len(out):,}행")
print("완료. Claude에게 알려 주세요.")
