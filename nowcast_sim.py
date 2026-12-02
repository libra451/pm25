# nowcast_sim.py
# '오늘' 예보를 그날 측정값으로 고치는 방법 시험.
# h시까지 측정된 시간은 실제값, 남은 시간은 (α × 모델 예보 + (1-α) × 최근 3시간 평균)으로 채워 하루 평균을 낸다.
#   python nowcast_sim.py
import json
import numpy as np, pandas as pd

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
HOURS = [3, 6, 9, 12, 15, 18, 21]


def run(hourly_csv, pred_csv, pred_col, label):
    h = pd.read_csv(hourly_csv, encoding="utf-8-sig", parse_dates=["time"])
    h["day"] = (h["time"] - pd.Timedelta(hours=1)).dt.normalize()
    h["hr"] = (h["time"] - h["day"]).dt.total_seconds() // 3600          # 1 ~ 24
    h["real"] = h["pm25"].where(h["pm25_missing"] == 0)
    p = pd.read_csv(pred_csv, encoding="utf-8-sig", parse_dates=["target_day"])
    p = p[p.lead == 1].set_index("target_day")[pred_col]
    out = {}
    for hh in HOURS:
        errs = {a: [] for a in ALPHAS}
        base_err = []
        for d, g in h.groupby("day"):
            if d not in p.index or g["real"].notna().sum() < 18:
                continue
            actual = g["real"].mean()
            known = g[(g.hr <= hh)]["real"].dropna()
            if len(known) < hh * 0.7:
                continue
            last3 = g[(g.hr <= hh) & (g.hr > hh - 3)]["real"].dropna()
            last3 = last3.mean() if len(last3) else known.mean()
            base_err.append(abs(p[d] - actual))
            for a in ALPHAS:
                rest = a * p[d] + (1 - a) * last3
                est = (known.sum() + (24 - len(known)) * rest) / 24
                errs[a].append(abs(est - actual))
        out[hh] = {"n": len(base_err), "model_only": float(np.mean(base_err)),
                   **{f"a{a}": float(np.mean(v)) for a, v in errs.items()}}
    print(f"\n{label}  (오늘 하루 평균 오차, ㎍/㎥)")
    print("   시각   일수  고치기 전 " + " ".join(f"α={a:<4}" for a in ALPHAS))
    for hh, r in out.items():
        print(f"  {hh:2d}시  {r['n']:4d}   {r['model_only']:5.2f}   " + " ".join(f"{r[f'a{a}']:5.2f} " for a in ALPHAS))
    return out


rec = run("data/processed/모현동_recent_near_clean.csv", "/tmp/final_test_1/results/recent_hindcast.csv", "lstm_fix",
          "최근 3개월 (2026-09 ~ 12/1) — 고르는 데 씀")
best = {hh: min(ALPHAS, key=lambda a: r[f"a{a}"]) for hh, r in rec.items()}
print("  고른 α (시각별):", best)
t24 = run("data/processed/모현동_near_clean.csv", "results/stack_cams_test2024_m4.csv", "final_fix", "2024년 테스트 — 확인용")
print("  2024에서 고른 α로:", {hh: round(t24[hh][f"a{a}"], 2) for hh, a in best.items()},
      " / 고치기 전:", {hh: round(t24[hh]["model_only"], 2) for hh in HOURS})
json.dump({"alpha": best, "recent": rec, "test2024": t24}, open("results/nowcast_sim.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
