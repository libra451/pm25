# sim_bias.py
# 최근 오차 보정 시뮬레이션: 예보하는 날 이미 결과를 아는 지난 N일 예보의 평균 오차(며칠 뒤별)를 빼 본다.
import sys, pandas as pd, numpy as np
f, col = sys.argv[1], sys.argv[2]
d = pd.read_csv(f, parse_dates=["base_day"]).dropna(subset=["actual", col])
if "target_day" not in d: d["target_day"] = d.base_day + pd.to_timedelta(d.lead, unit="D")
d["target_day"] = pd.to_datetime(d["target_day"])
d["err"] = d[col] - d["actual"]
g = lambda v: pd.cut(np.round(v), [-1, 15, 35, 999], labels=["좋음", "보통", "나쁨+"])
for N in [14, 28]:
    fix = []
    for r in d.itertuples():
        issue = r.base_day + pd.Timedelta(days=1)                    # 예보하는 날 (기준일 다음날 0시 반)
        past = d[(d.lead == r.lead) & (d.target_day < issue) & (d.target_day >= issue - pd.Timedelta(days=N))]
        fix.append(r.__getattribute__(col) - (past.err.mean() if len(past) >= 5 else 0))
    d[f"fix{N}"] = np.clip(fix, 0, None)
out = []
for name, c in [("보정 없음", col), ("최근 14일 보정", "fix14"), ("최근 28일 보정", "fix28")]:
    v = [(d[d.lead == k][c] - d[d.lead == k].actual).abs().mean() for k in range(1, 8)]
    b = [(d[d.lead == k][c] - d[d.lead == k].actual).mean() for k in range(1, 8)]
    dist = g(d[c]).value_counts(normalize=True).reindex(["좋음", "보통", "나쁨+"]) * 100
    print(f"{name:12s} MAE " + " ".join(f"{x:4.1f}" for x in v) + f" 평균 {np.mean(v):.2f} | 치우침 "
          + " ".join(f"{x:+.1f}" for x in b) + f" | 좋음/보통/나쁨+ {dist['좋음']:.0f}/{dist['보통']:.0f}/{dist['나쁨+']:.0f}%")
a = g(d.actual).value_counts(normalize=True).reindex(["좋음", "보통", "나쁨+"]) * 100
print(f"{'실제':12s}" + " " * 74 + f"좋음/보통/나쁨+ {a['좋음']:.0f}/{a['보통']:.0f}/{a['나쁨+']:.0f}%")
