# diagnose.py
# 3일 뒤부터 예보가 평균으로 모이는 원인이 모델인지 자료인지 확인한다.
#
#   python diagnose.py
#   → results/diagnose.json, results/diagnose_autocorr.png
#
# 1) 자기상관: 계절을 뺀 하루 평균 PM2.5가 k일 뒤 값과 얼마나 관련 있나 (학습 구간)
# 2) 모델 비교: 같은 입력으로 선형회귀 / 그래디언트 부스팅 / 평년값(그 달 평균)을
#    LSTM과 같은 테스트 기준일에서 비교
# 3) 납작함: 예보값의 표준편차 ÷ 실제값의 표준편차 (1이면 실제만큼 출렁임, 0이면 늘 같은 값)

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
import matplotlib
matplotlib.use("Agg")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt

LEAD = 7
NEAR = ["pm25_baengnyeong", "pm25_buan", "pm25_gunsan", "pm25_gimje", "pm25_jeonju"]

df = pd.read_csv("data/processed/모현동_near_clean.csv", encoding="utf-8-sig", parse_dates=["time"])
df = df[df["time"] > "2017-01-01"]
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
df = df[df.groupby("day")["time"].transform("size") == 24]

real = df["pm25"].where(df["pm25_missing"] == 0)
daily = pd.DataFrame({
    "y": real.groupby(df["day"]).mean(),                       # 정답 (실측만)
    "ok": (df["pm25_missing"] == 0).groupby(df["day"]).sum() >= 18,
})
for c in ["pm25", "pm10", "o3", "no2"] + NEAR:
    daily[c] = df.groupby("day")[c].mean()                      # 입력 (채운 값 포함)
daily["pm25_last6"] = df[df["time"].dt.hour.isin([19, 20, 21, 22, 23, 0])].groupby("day")["pm25"].mean()
daily = daily.asfreq("D")

test = pd.read_csv("results/week_test_predictions_near.csv", parse_dates=["base_day", "target_day"])
test_start = test["target_day"].min()
train_end = pd.Timestamp("2022-08-26")      # train_week.py 학습 구간 끝 (week_metrics_near.json)
m = json.load(open("results/week_metrics_near.json", encoding="utf-8"))
train_end = pd.Timestamp(m["train_period"].split(" ~ ")[1])
val_end = pd.Timestamp(m["val_period"].split(" ~ ")[1])
print(f"학습 ~{train_end.date()}  검증 ~{val_end.date()}  테스트 {test_start.date()}~")

# ---------------------------------------------------------------
# 1) 자기상관 (학습 구간, 계절 평균을 뺀 값)
# ---------------------------------------------------------------
tr = daily[daily.index <= train_end].copy()
clim_doy = tr.groupby(tr.index.month)["y"].mean()               # 그 달 평균 (평년값)
anom = daily["y"] - daily.index.month.map(clim_doy).values
acf = {k: float(anom[daily.index <= train_end].autocorr(lag=k)) for k in range(1, 8)}
print("\n[1] 계절을 뺀 하루 평균의 자기상관 (오늘 값과 k일 뒤 값의 상관)")
print("    " + "  ".join(f"{k}일:{v:.2f}" for k, v in acf.items()))

# 주변 측정소 오늘 값과 모현동 k일 뒤 값의 상관
cross = {}
for c in NEAR:
    a = daily[c] - daily.index.month.map(tr.groupby(tr.index.month)[c].mean()).values
    cross[c] = {k: float(a[daily.index <= train_end].corr(anom.shift(-k)[daily.index <= train_end]))
                for k in range(1, 8)}
print("    주변 측정소 오늘 → 모현동 k일 뒤 상관")
for c, v in cross.items():
    print(f"    {c:18s}" + "  ".join(f"{k}일:{x:.2f}" for k, x in v.items()))

# ---------------------------------------------------------------
# 2) 같은 입력, 다른 모델
# ---------------------------------------------------------------
FEATS = ["pm25", "pm10", "o3", "no2"] + NEAR


def make(idx):
    rows = []
    for b in idx:
        r = {}
        for lag in range(7):
            d = b - pd.Timedelta(days=lag)
            for c in FEATS:
                r[f"{c}_l{lag}"] = daily.at[d, c] if d in daily.index else np.nan
        r["pm25_last6"] = daily.at[b, "pm25_last6"]
        doy = (b + pd.Timedelta(days=1)).dayofyear
        r["doy_sin"], r["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        r["dow"] = (b + pd.Timedelta(days=1)).dayofweek
        rows.append(r)
    return pd.DataFrame(rows, index=idx)


bases_tr = [b for b in daily.index[7:-LEAD] if b + pd.Timedelta(days=LEAD) <= train_end]
bases_te = sorted(test["base_day"].unique())
Xtr, Xte = make(bases_tr), make(bases_te)
keep = Xtr.notna().all(axis=1)
Xtr = Xtr[keep]

res, flat, preds = {}, {}, {}
for k in range(1, LEAD + 1):
    ytr = pd.Series([daily.at[b + pd.Timedelta(days=k), "y"] if daily.at[b + pd.Timedelta(days=k), "ok"] else np.nan
                     for b in Xtr.index], index=Xtr.index)
    ok = ytr.notna()
    lin = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Xtr[ok], ytr[ok])
    gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                        random_state=0).fit(Xtr[ok], ytr[ok])
    preds[k] = {"선형회귀": lin.predict(Xte.fillna(Xtr.mean())),
                "그래디언트 부스팅": gbm.predict(Xte)}

rows = []
for i, b in enumerate(bases_te):
    for k in range(1, LEAD + 1):
        t = b + pd.Timedelta(days=k)
        rows.append({"base_day": b, "lead": k, "lin": preds[k]["선형회귀"][i], "gbm": preds[k]["그래디언트 부스팅"][i],
                     "clim": clim_doy[t.month]})
cmp = test.merge(pd.DataFrame(rows), on=["base_day", "lead"]).dropna(subset=["actual"])

names = {"lstm": "LSTM", "lin": "선형회귀", "gbm": "그래디언트 부스팅", "clim": "평년값(그 달 평균)",
         "base_C": "최근 7일 평균 유지"}
print(f"\n[2] 같은 테스트 기준일({cmp['base_day'].nunique()}개)에서 MAE (㎍/㎥)")
print(" " * 22 + "".join(f"{k}일뒤 " for k in range(1, 8)) + " 평균")
for c, n in names.items():
    v = [float((cmp[cmp.lead == k][c] - cmp[cmp.lead == k]["actual"]).abs().mean()) for k in range(1, 8)]
    res[n] = v
    print(f"{n:20s}" + "".join(f"{x:5.1f} " for x in v) + f"{np.mean(v):5.1f}")

# 설명력 R²: 평년값 대비 오차를 얼마나 줄였나
print("\n    평년값 대비 개선 (1 - MSE모델/MSE평년값), 0이면 평년값과 같음")
skill = {}
for c in ["lstm", "lin", "gbm"]:
    s = []
    for k in range(1, 8):
        d = cmp[cmp.lead == k]
        s.append(float(1 - ((d[c] - d.actual) ** 2).mean() / ((d.clim - d.actual) ** 2).mean()))
    skill[names[c]] = s
    print(f"    {names[c]:16s}" + "  ".join(f"{k + 1}일:{x:+.2f}" for k, x in enumerate(s)))

# ---------------------------------------------------------------
# 3) 납작함
# ---------------------------------------------------------------
print("\n[3] 예보값 표준편차 ÷ 실제값 표준편차")
for c in ["lstm", "gbm"]:
    v = [float(cmp[cmp.lead == k][c].std() / cmp[cmp.lead == k]["actual"].std()) for k in range(1, 8)]
    flat[names[c]] = v
    print(f"    {names[c]:16s}" + "  ".join(f"{k + 1}일:{x:.2f}" for k, x in enumerate(v)))

json.dump({"autocorr": acf, "cross_corr": cross, "lead_mae": res, "skill_vs_climatology": skill,
           "spread_ratio": flat, "test_base_days": int(cmp["base_day"].nunique())},
          open("results/diagnose.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(list(acf), list(acf.values()), "o-", lw=2.5, label="모현동 → 모현동")
for c, v in cross.items():
    ax.plot(list(v), list(v.values()), "o-", lw=1, alpha=.7, label=c.replace("pm25_", "") + " → 모현동")
ax.axhline(0, color="gray", lw=.8)
ax.set_xlabel("며칠 뒤")
ax.set_ylabel("상관 (계절 제거)")
ax.set_title("오늘 미세먼지가 며칠 뒤까지 영향을 주나")
ax.legend(fontsize=8)
ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig("results/diagnose_autocorr.png", dpi=150)
print("\n저장: results/diagnose.json, results/diagnose_autocorr.png")
