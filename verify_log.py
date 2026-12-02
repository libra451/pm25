# verify_log.py
# 매일 기록해 둔 예보(docs/history/날짜.json)를 실제 측정값과 맞춰 '실전 성적'을 낸다.
# 지난 기간 자료로 잰 성능과 달리, 실제로 그날 낸 예보 그대로라 가장 정직한 성적이다.
#
#   python verify_log.py           (update_forecast.py 가 예보 뒤에 부른다)
#   → docs/verify.json  (페이지의 '실전 성적' 칸이 읽는다)
#
# 실제값: data/processed/모현동_recent_near_clean.csv 의 하루 평균 (측정 18시간 이상인 날만)

import json
from pathlib import Path

import numpy as np
import pandas as pd

HIST = Path("docs/history")
CSV = "data/processed/모현동_recent_near_clean.csv"
GR = ["좋음", "보통", "나쁨", "매우나쁨"]


def grade(v):
    v = round(v)
    return GR[0] if v <= 15 else GR[1] if v <= 35 else GR[2] if v <= 75 else GR[3]


rows = []
for f in sorted(HIST.glob("*.json")):
    h = json.load(open(f, encoding="utf-8"))
    for d in h["daily"]:
        rows.append({"issued": f.stem, "date": d["date"], "lead": d["lead"], "pm25": d["pm25"]})
if not rows:
    raise SystemExit("기록된 예보가 아직 없습니다.")
r = pd.DataFrame(rows)

df = pd.read_csv(CSV, encoding="utf-8-sig", parse_dates=["time"])
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d")
real = df["pm25"].where(df["pm25_missing"] == 0)
mean = real.groupby(df["day"]).mean()
cnt = (df["pm25_missing"] == 0).groupby(df["day"]).sum()
today = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")
done = [d for d in mean.index if cnt[d] >= 18 and d < today]           # 하루가 끝난 날만
r["actual"] = r["date"].map(lambda d: round(float(mean[d]), 1) if d in done else np.nan)
ok = r.dropna(subset=["actual"])

by_lead = []
for k in range(1, 8):
    x = ok[ok.lead == k]
    if len(x):
        by_lead.append({"lead": k, "n": int(len(x)), "mae": round(float((x.pm25 - x.actual).abs().mean()), 2),
                        "grade_acc": round(float((x.pm25.map(grade) == x.actual.map(grade)).mean()), 3)})

recent = []
near_dates = sorted(ok[ok.lead <= 3].date.unique())          # 3일 뒤 이내 예보가 있는 날만
for d in near_dates[-10:]:
    x = ok[ok.date == d].set_index("lead")
    item = {"date": d, "actual": float(x.actual.iloc[0])}
    for k in (1, 2, 3):
        if k in x.index:
            item[f"lead{k}"] = float(x.at[k, "pm25"])
    recent.append(item)

out = {"since": r.issued.min(), "issued_days": int(r.issued.nunique()), "checked": int(len(ok)),
       "by_lead": by_lead, "recent": recent,
       "updated_at": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M")}
json.dump(out, open("docs/verify.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"실전 성적: 기록 {out['issued_days']}일치 (첫 기록 {out['since']}), 맞춰 본 예보 {out['checked']}건")
for b in by_lead:
    print(f"  {b['lead']}일 뒤  {b['n']}건  MAE {b['mae']:.1f}  등급 적중 {b['grade_acc'] * 100:.0f}%")
print("저장: docs/verify.json")
