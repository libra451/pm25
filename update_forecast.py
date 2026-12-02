# update_forecast.py
# 오늘 기준 주간 예보를 만든다:
#   최근 3개월 측정값(모현동 + 주변 측정소 5곳) + 날씨 예보·지난 날씨 예보 + CAMS 대기질 예보(Open-Meteo)
#   → 정리 → LSTM 예보 → CAMS 2단계 → 최근 28일 오차 보정 → docs/forecast.json
#
#   (처음 한 번) 명령 프롬프트에서 API 키를 환경변수로 등록
#       setx AIRKOREA_KEY "공공데이터포털에서_받은_일반인증키(Decoding)"
#       → 창을 닫고 새로 열어야 적용된다
#   python update_forecast.py
#
# 끝나면 docs/forecast.json 이 바뀐다. GitHub에 올리면 페이지가 갱신된다.
#   git add docs/forecast.json
#   git commit -m "예보 갱신"
#   git push

import os
import subprocess
import sys

from airkorea_api import MAIN, fetch_all, fetch_cams_forecast, fetch_weather_forecast, fetch_weather_prevruns

CLEAN = f"data/processed/{MAIN}_recent_near_clean.csv"

df, raw = fetch_all("3MONTH")      # 최근 오차 보정에 6주 넘게 필요
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
raw.to_csv(f"data/raw/{MAIN}_recent.csv", index=False, encoding="utf-8-sig")
df.to_csv(CLEAN, encoding="utf-8-sig")
print(f"[정리] {len(df)}시간 → {CLEAN}")

WX = "data/raw/weather_forecast.csv"
fetch_weather_forecast().to_csv(WX, index=False, encoding="utf-8-sig")
PREV = "data/raw/weather_prevruns_recent.csv"
prev = fetch_weather_prevruns()
CAMS = "data/raw/cams_recent.csv"
cams = fetch_cams_forecast()

env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
cmd = [sys.executable, "predict_week.py", CLEAN, "--station", MAIN, "--weather", WX]
if prev is not None:
    prev.to_csv(PREV, index=False, encoding="utf-8-sig")
    cmd += ["--prevruns", PREV]
if cams is not None:
    cams.to_csv(CAMS, index=False, encoding="utf-8-sig")
    cmd += ["--cams", CAMS]
print(f"\n[실행] python {' '.join(cmd[1:])}")
if subprocess.run(cmd, env=env).returncode != 0:
    sys.exit("predict_week.py 에서 멈췄습니다.")

# 미세먼지(PM10): 같은 자료로 PM10 모델을 돌려 따로 저장한다. 실패해도 PM2.5 예보는 그대로 둔다.
if os.path.exists("results/week_model_wxn_pm10.pt"):
    cmd10 = cmd + ["--target", "pm10", "--out", "docs/forecast_pm10.json"]
    print(f"\n[실행] python {' '.join(cmd10[1:])}")
    if subprocess.run(cmd10, env=env).returncode != 0:
        print("  ! PM10 예보에서 멈췄습니다. PM2.5 예보는 저장됐습니다.")
print("\n완료. docs/forecast.json (+ forecast_pm10.json) 을 GitHub에 올리면 페이지가 바뀝니다.")
