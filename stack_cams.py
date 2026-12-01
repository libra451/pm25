# stack_cams.py
# 2단계 모델: 기존 예보(LSTM + 날씨 예보)에 CAMS 대기질 예보를 더해 최종값을 낸다.
#
#   python stack_cams.py
#
# 1) 2022-08 ~ 2024-12 기준일마다 기존 모델 예보를 만든다.
#      날씨: 2024년 이후는 그때 나온 k일 전 예보, 그 전은 실제 날씨 + 실제 예보 오차(2025~2026에서 뽑음)
# 2) CAMS 하루 평균(익산, 서해 중부)을 붙인다.
# 3) 며칠 뒤별로 선형 회귀를 2022-08 ~ 2023-12 로 학습한다. 2024년 테스트는 마지막에 한 번만 본다.
#      (선형으로 둔 이유: 계수만 저장하면 돼서 PC·GitHub의 라이브러리 버전과 상관없이 같은 결과가 나온다)
# 4) 2024년 테스트와 최근 기간(공식 예보 비교)을 평가한다.
#
# 주의: 지난 기간의 CAMS 값은 짧은 예보를 이어 붙인 자료라 3~5일 뒤는 실제보다 유리하게 나온다.

import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from weather_feat import daily_weather, prevruns_daily

LEAD, BAD = 7, 35.5
STACK_TRAIN_END = pd.Timestamp("2023-12-31")
SEL_SPLIT = pd.Timestamp("2023-06-30")


class WeekLSTMWx(nn.Module):
    def __init__(self, n_feat, hidden, n_wx, lead):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Sequential(nn.Linear(hidden + n_wx, 64), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, lead))

    def forward(self, x, f):
        out, _ = self.lstm(x)
        return self.head(torch.cat([self.drop(out[:, -1, :]), f], dim=1))


ck = torch.load("results/week_model_wxn.pt", map_location="cpu")
FEATS, DIN = ck["features"], ck["days_in"]
mu, sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)
w_mu, w_sd = np.array(ck["w_mu"], np.float32), np.array(ck["w_sd"], np.float32)
model = WeekLSTMWx(len(FEATS), ck["hidden"], LEAD * len(w_mu), LEAD)
model.load_state_dict(ck["state"])
model.eval()

# ---------------------------------------------------------------
# 1) 기존 모델 예보 (2022-08 ~ 2024-12)
# ---------------------------------------------------------------
df = pd.read_csv("data/processed/모현동_near_clean.csv", encoding="utf-8-sig", parse_dates=["time"])
df = df[df["time"] > "2022-07-20"].reset_index(drop=True)
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
df = df[df.groupby("day")["time"].transform("size") == 24].reset_index(drop=True)
days = list(df["day"].unique())
nd = len(days)
H = ((df[FEATS].values.astype(np.float32) - mu) / sd).reshape(nd, 24, len(FEATS))
real = df["pm25"].where(df["pm25_missing"] == 0)
dmean = real.groupby(df["day"]).mean().values
dok = ((df["pm25_missing"] == 0).groupby(df["day"]).sum() >= 18).values
dfill = 1 - (df["pm25_missing"] == 0).groupby(df["day"]).sum().values / 24
din_mean = df.groupby("day")["pm25"].mean().values

arch = daily_weather(pd.read_csv("data/raw/weather_archive.csv", encoding="utf-8-sig"))
prev = pd.read_csv("data/raw/weather_prevruns.csv", encoding="utf-8-sig")
P = prevruns_daily(prev)
pool_win = arch.index[arch.index >= "2025-01-01"]
ERR = {k: ((v.reindex(pool_win) - arch.reindex(pool_win)) / w_sd).dropna().values.astype(np.float32)
       for k, v in P.items()}
rng = np.random.default_rng(0)

recs = []
for i in range(DIN - 1, nd - LEAD):
    b = days[i]
    if days[i + LEAD] - days[i - DIN + 1] != pd.Timedelta(days=DIN + LEAD - 1):
        continue
    if dfill[i - DIN + 1:i + 1].mean() > 0.3:
        continue
    tg = pd.DatetimeIndex(days[i + 1:i + LEAD + 1])
    fp = np.stack([P[k + 1].reindex([t]).values[0] for k, t in enumerate(tg)])
    if not np.isnan(fp).any():
        f, src = (fp - w_mu) / w_sd, "prevruns"
    else:
        fa = arch.reindex(tg).values
        if np.isnan(fa).any():
            continue
        f = (fa - w_mu) / w_sd
        for k in range(LEAD):
            f[k] += ERR[k + 1][rng.integers(len(ERR[k + 1]))]
        src = "archive+err"
    x = H[i - DIN + 1:i + 1].reshape(-1, len(FEATS))
    with torch.no_grad():
        p = model(torch.tensor(x[None]), torch.tensor(f.astype(np.float32).reshape(1, -1))).numpy()[0] * sd[0] + mu[0]
    for k in range(LEAD):
        recs.append({"base_day": b, "lead": k + 1, "target_day": tg[k],
                     "actual": dmean[i + k + 1] if dok[i + k + 1] else np.nan,
                     "base_pred": float(p[k]), "obs_base": float(din_mean[i]), "wx_src": src})
R = pd.DataFrame(recs)
print(f"[1] 기존 모델 예보 {R.base_day.nunique()}개 기준일 ({R.base_day.min().date()} ~ {R.base_day.max().date()})")


# ---------------------------------------------------------------
# 2) CAMS 하루 평균
# ---------------------------------------------------------------
def cams_daily(path="data/raw/cams.csv"):
    c = pd.read_csv(path, encoding="utf-8-sig")
    c["day"] = pd.to_datetime(c["time"]).dt.normalize()
    g = c.groupby(["point", "day"])[["pm2_5", "dust", "aerosol_optical_depth"]].mean().unstack(0)
    g.columns = [f"cams_{v}_{p}" for v, p in g.columns]
    return g


CAMS = cams_daily()
CF = ["cams_pm2_5_iksan", "cams_pm2_5_yellowsea", "cams_dust_iksan", "cams_aerosol_optical_depth_iksan"]


def add_cams(r):
    r = r.join(CAMS[CF], on="target_day")
    r = r.join(CAMS[["cams_pm2_5_iksan"]].rename(columns={"cams_pm2_5_iksan": "cams_base"}), on="base_day")
    return r


R = add_cams(R)
X_COLS = ["base_pred"] + CF + ["cams_base", "obs_base"]

# ---------------------------------------------------------------
# 3) 며칠 뒤별 2단계 모델
# ---------------------------------------------------------------
tr_all = R[(R.target_day <= STACK_TRAIN_END)].dropna(subset=X_COLS + ["actual"])
te = R[(R.base_day >= "2024-01-19") & (R.wx_src == "prevruns")].dropna(subset=X_COLS)


def make_models():
    return {"선형": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 15)))}


choice, fitted = {}, {}
print("\n[3] 기존 그대로 vs 선형 2단계 (2022-08~2023-06 학습 → 2023-07~12 MAE)")
for k in range(1, LEAD + 1):
    a = tr_all[(tr_all.lead == k) & (tr_all.target_day <= SEL_SPLIT)]
    v = tr_all[(tr_all.lead == k) & (tr_all.target_day > SEL_SPLIT)]
    scores = {"기존 그대로": float((v.base_pred - v.actual).abs().mean())}
    for n, m in make_models().items():
        m.fit(a[X_COLS], a.actual)
        scores[n] = float((m.predict(v[X_COLS]) - v.actual).abs().mean())
    best = min(scores, key=scores.get)
    choice[k] = best
    print(f"    {k}일 뒤  " + "  ".join(f"{n} {s:.2f}" for n, s in scores.items()) + f"  → {best}")
    if best != "기존 그대로":
        m = make_models()[best]
        full = tr_all[tr_all.lead == k]
        m.fit(full[X_COLS], full.actual)
        fitted[k] = m


def stack_predict(r):
    out = r["base_pred"].copy()
    for k, m in fitted.items():
        idx = r.lead == k
        if idx.any():
            out[idx] = m.predict(r.loc[idx, X_COLS])
    return np.clip(out, 0, None)


def roll_fix(r, col, n=28):
    r = r.copy()
    r["err"] = r[col] - r["actual"]
    out = []
    for row in r.itertuples():
        issue = row.base_day + pd.Timedelta(days=1)
        past = r[(r.lead == row.lead) & (r.target_day < issue) & (r.target_day >= issue - pd.Timedelta(days=n))
                 & r.err.notna()]
        out.append(max(getattr(row, col) - (past.err.mean() if len(past) >= 5 else 0), 0))
    return np.array(out)


def grade(v):
    v = np.round(v)
    return np.select([v <= 15, v <= 35, v <= 75], ["좋음", "보통", "나쁨"], "매우나쁨")


def report(r, cols, title):
    ok = r.dropna(subset=["actual"])
    print(f"\n{title}  (기준일 {ok.base_day.nunique()}개, {ok.target_day.min().date()} ~ {ok.target_day.max().date()})")
    print(f"    {'':26s}" + "".join(f"{k}일 " for k in range(1, 8)) + "  평균  등급적중  나쁨 적중/헛경보/CSI")
    out = {}
    for name, c in cols.items():
        mae = [float((ok[ok.lead == k][c] - ok[ok.lead == k].actual).abs().mean()) for k in range(1, 8)]
        acc = float((grade(ok[c]) == grade(ok.actual)).mean())
        f, t = ok[c] > BAD, ok.actual > BAD
        h, mi, fa = int((f & t).sum()), int((~f & t).sum()), int((f & ~t).sum())
        csi = h / max(h + mi + fa, 1)
        print(f"    {name:26s}" + "".join(f"{x:3.1f} " for x in mae) + f" {np.mean(mae):4.2f}  {acc * 100:4.0f}%"
              f"    {h}/{h + mi} · {fa}건 · {csi:.2f}")
        out[name] = {"mae": [round(x, 2) for x in mae], "grade_acc": round(acc, 3), "bad_hit": h, "bad_total": h + mi,
                     "false_alarm": fa, "csi": round(csi, 3)}
    return out


te = te.copy()
te["stack"] = stack_predict(te)
te["base_fix"] = roll_fix(te, "base_pred")
te["stack_fix"] = roll_fix(te, "stack")
res = {"choice": choice}
res["test_2024"] = report(te, {"기존 (LSTM+날씨)": "base_pred", "기존 + 28일 보정 (지금 페이지)": "base_fix",
                               "+ CAMS 2단계": "stack", "+ CAMS 2단계 + 28일 보정": "stack_fix"},
                          "[4] 2024년 테스트 (그때 나온 날씨 예보)")

# ---------------------------------------------------------------
# 5) 최근 기간 + 공식 예보 비교
# ---------------------------------------------------------------
rh = pd.read_csv("results/recent_hindcast.csv", encoding="utf-8-sig", parse_dates=["base_day", "target_day"])
rh = rh.rename(columns={"lstm": "base_pred"})
src = pd.read_csv("data/processed/모현동_recent_near_clean.csv", encoding="utf-8-sig", parse_dates=["time"])
src["day"] = (src["time"] - pd.Timedelta(hours=1)).dt.normalize()
rh = rh.join(src.groupby("day")["pm25"].mean().rename("obs_base"), on="base_day")
rh = add_cams(rh).dropna(subset=X_COLS)
rh["stack"] = stack_predict(rh)
rh["base_fix"] = roll_fix(rh, "base_pred")
rh["stack_fix"] = roll_fix(rh, "stack")
res["recent"] = report(rh, {"기존 + 28일 보정 (지금 페이지)": "base_fix", "+ CAMS 2단계": "stack",
                            "+ CAMS 2단계 + 28일 보정": "stack_fix"}, "[5] 최근 기간 (실시간 자료)")

off = pd.read_csv("data/raw/official_daily.csv", encoding="utf-8-sig")
off = off[off["issued"].str.contains("23시")].copy()
off["lead"] = (pd.to_datetime(off["target"]) - pd.to_datetime(off["issued"].str[:10])).dt.days
off["target_day"] = pd.to_datetime(off["target"])
off = off[off.lead >= 1].drop_duplicates(["target_day", "lead"])[["target_day", "lead", "grade"]]
cmp = rh.merge(off, on=["target_day", "lead"]).dropna(subset=["actual", "grade"])
print(f"\n[6] 공식 예보와 비교 ({cmp.target_day.min().date()} ~ {cmp.target_day.max().date()}, 정답 모현동 등급)")
res["official"] = {}
for k in (1, 2):
    c = cmp[cmp.lead == k]
    tg = grade(c.actual)
    row = {"days": len(c), "공식": float((c.grade.values == tg).mean())}
    for n, col in [("지금 페이지", "base_fix"), ("CAMS 2단계", "stack"), ("CAMS 2단계+보정", "stack_fix")]:
        row[n] = float((grade(c[col]) == tg).mean())
    res["official"][k] = row
    print(f"    {k}일 뒤 {row['days']}일  " + "  ".join(f"{n} {v * 100:.0f}%" for n, v in row.items() if n != "days"))
bad = cmp[cmp.actual > BAD]
for r_ in bad.itertuples():
    print(f"    나쁨 {r_.target_day.date()} ({r_.lead}일 뒤): 실제 {r_.actual:.0f}, 공식 {r_.grade}, "
          f"지금 {r_.base_fix:.0f}, CAMS 2단계 {r_.stack:.0f}, +보정 {r_.stack_fix:.0f}, CAMS 원값 {r_.cams_pm2_5_iksan:.0f}")

json.dump(res, open("results/stack_cams.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
coef = {}
for k, m in fitted.items():
    sc, rg = m.named_steps["standardscaler"], m.named_steps["ridgecv"]
    coef[k] = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": rg.coef_.tolist(),
               "intercept": float(rg.intercept_), "alpha": float(rg.alpha_)}
json.dump({"x_cols": X_COLS, "cams_cols": CF, "leads": coef,
           "note": "pred = intercept + sum(coef * (x - mean) / scale), 0 미만은 0. 없는 며칠 뒤는 기존 예보 그대로"},
          open("results/stack_cams_coef.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
for k, c in coef.items():
    print(f"    {k}일 뒤 계수: " + ", ".join(f"{n} {v:+.2f}" for n, v in zip(X_COLS, c["coef"])))
te.to_csv("results/stack_cams_test2024.csv", index=False, encoding="utf-8-sig")
rh.to_csv("results/stack_cams_recent.csv", index=False, encoding="utf-8-sig")
print("\n저장: results/stack_cams.json, stack_cams_coef.json, stack_cams_test2024.csv, stack_cams_recent.csv")
