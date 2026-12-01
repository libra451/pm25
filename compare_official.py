# compare_official.py
# 에어코리아 공식 예보(전북 등급)와 우리 모델을 같은 날짜, 같은 조건에서 비교한다.
#
#   python fetch_official.py      (공식 예보 받기, 최근 약 한 달만 제공됨)
#   python recent_hindcast.py     (우리 모델의 최근 예보를 하루씩 다시 내 보기)
#   python compare_official.py
#
# 맞춰 보는 방법
#   우리 1일 뒤(오늘) 예보는 그날 0시 반에 낸다 → 공식은 전날 23시 발표의 '오늘' 예보와 비교
#   우리 2일 뒤 → 공식은 이틀 전 23시 발표의 '모레가 아닌 내일' 예보 (즉 대상일 기준 이틀 전 23시)
#   (공식 05시·11시 발표는 우리보다 늦게 나오므로 쓰지 않는다)
# 정답: 모현동 측정소 하루 평균의 등급. 공식 예보는 '전북 권역' 등급이라 지점과 차이가 있을 수 있다.

import json

import numpy as np
import pandas as pd

GRADES = ["좋음", "보통", "나쁨", "매우나쁨"]


def grade(v):
    v = np.round(v)
    return np.select([v <= 15, v <= 35, v <= 75], GRADES[:3], GRADES[3])


off = pd.read_csv("data/raw/official_daily.csv", encoding="utf-8-sig")
off = off[off["issued"].str.contains("23시")].copy()
off["issued_day"] = pd.to_datetime(off["issued"].str[:10])
off["target"] = pd.to_datetime(off["target"])
off["lead"] = (off["target"] - off["issued_day"]).dt.days      # 0: 그날 23시 발표의 당일(이미 지남), 1: 다음날 ...
off = off[off["lead"] >= 1].drop_duplicates(["target", "lead"])

import os
src = "results/recent_hindcast.csv" if os.path.exists("results/recent_hindcast.csv") else "results/recent_validation.csv"
r = pd.read_csv(src, encoding="utf-8-sig", parse_dates=["base_day", "target_day"])
col = "lstm_fix" if "lstm_fix" in r else "lstm"
r = r[r["lead"] <= 3]

rows = []
for lead in (1, 2):              # 공식 23시 발표는 '모레'(우리 2일 뒤)까지만 있다
    ours = r[r["lead"] == lead][["target_day", "actual", col]]
    o = off[off["lead"] == lead][["target", "grade"]].rename(columns={"target": "target_day", "grade": "official"})
    m = ours.merge(o, on="target_day").dropna(subset=["actual", "official"])
    if m.empty:
        continue
    m["true_g"] = grade(m["actual"])
    m["ours_g"] = grade(m[col])
    bad_t = m["true_g"].isin(["나쁨", "매우나쁨"])
    rec = {"lead": lead, "days": len(m), "period": f"{m.target_day.min().date()} ~ {m.target_day.max().date()}",
           "acc_official": float((m.official == m.true_g).mean()), "acc_ours": float((m.ours_g == m.true_g).mean()),
           "bad_days": int(bad_t.sum()),
           "bad_hit_official": int((m.official.isin(["나쁨", "매우나쁨"]) & bad_t).sum()),
           "bad_hit_ours": int((m.ours_g.isin(["나쁨", "매우나쁨"]) & bad_t).sum()),
           "bad_said_official": int(m.official.isin(["나쁨", "매우나쁨"]).sum()),
           "bad_said_ours": int(m.ours_g.isin(["나쁨", "매우나쁨"]).sum())}
    rows.append(rec)
    m.assign(lead=lead).to_csv(f"results/compare_official_lead{lead}.csv", index=False, encoding="utf-8-sig")

print("공식 예보(전북, 23시 발표) vs 우리 모델 — 정답은 모현동 하루 평균 등급")
print(" 며칠뒤  일수   등급 적중(공식)  등급 적중(우리)   실제 나쁨  맞힘(공식/우리)  나쁨이라 함(공식/우리)")
for x in rows:
    print(f"  {x['lead']}일    {x['days']:3d}     {x['acc_official'] * 100:5.0f}%        {x['acc_ours'] * 100:5.0f}%"
          f"        {x['bad_days']:3d}      {x['bad_hit_official']}/{x['bad_hit_ours']}            "
          f"{x['bad_said_official']}/{x['bad_said_ours']}")
if rows:
    print(f"  기간 {rows[0]['period']}")
json.dump(rows, open("results/compare_official.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
