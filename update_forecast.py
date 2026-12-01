# update_forecast.py
# 오늘 기준 주간 예보를 만든다:
#   최근 한 달 측정값(모현동 + 주변 측정소 5곳) + 앞으로 7일 날씨 예보(Open-Meteo)
#   → 정리 → 예보 → docs/forecast.json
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

from airkorea_api import MAIN, fetch_all, fetch_weather_forecast

CLEAN = f"data/processed/{MAIN}_recent_near_clean.csv"

df, raw = fetch_all("MONTH")
os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
raw.to_csv(f"data/raw/{MAIN}_recent.csv", index=False, encoding="utf-8-sig")
df.to_csv(CLEAN, encoding="utf-8-sig")
print(f"[정리] {len(df)}시간 → {CLEAN}")

WX = "data/raw/weather_forecast.csv"
fetch_weather_forecast().to_csv(WX, index=False, encoding="utf-8-sig")

env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
cmd = [sys.executable, "predict_week.py", CLEAN, "--station", MAIN, "--weather", WX]
print(f"\n[실행] python {' '.join(cmd[1:])}")
if subprocess.run(cmd, env=env).returncode != 0:
    sys.exit("predict_week.py 에서 멈췄습니다.")
print("\n완료. docs/forecast.json 을 GitHub에 올리면 페이지가 바뀝니다.")
