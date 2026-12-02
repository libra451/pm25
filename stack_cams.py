# stack_cams.py
# 2단계 모델: LSTM 예보(씨드 4개 평균)에 CAMS 대기질 예보·날씨 예보·최근 관측을 더해 최종값을 낸다.
#
#   python stack_cams.py
#
# 정하는 순서 (2024년은 마지막 확인용):
#   - 2단계 계수와 입력 묶음: 2022-08 ~ 2023-12. 묶음은 2023년을 석 달씩 3번 검증한 평균으로 고른다.
#       기본(익산·서해 CAMS) vs 확장(국외 유입 경로 CAMS 4곳 + 백령도·모현동 최근 6시간)
#   - 며칠 뒤별 섞는 비율 w (최종 = w × 2단계 + (1 - w) × LSTM)와 최근 오차 보정(안 함/14일/28일, 절반/전부):
#       운영 시점에 가장 가까운 최근 기간(2026년 가을, 모델이 본 적 없음)으로 고른다.
# CAMS가 며칠 뒤까지 있는지는 실행 시각마다 달라서(새벽 4일, 아침 이후 5일) 계수를 두 벌 만든다.
# 결과: results/stack_cams_coef.json (예보용), stack_cams.json, stack_cams_test2024.csv, page_accuracy.json
#
# 주의: 지난 기간의 CAMS 값은 짧은 예보를 이어 붙인 자료라 2일 뒤 이후는 실제보다 조금 유리하게 나온다.

import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from weather_feat import daily_weather, prevruns_daily

import os as _os
TARGET = _os.environ.get("TARGET", "pm25")          # TARGET=pm10 python stack_cams.py → 미세먼지
LEAD, BAD = 7, (35.5 if TARGET == "pm25" else 80.5)
FIT_END = pd.Timestamp("2023-12-31")
FOLDS = [("2023-03-31", "2023-06-30"), ("2023-06-30", "2023-09-30"), ("2023-09-30", "2023-12-31")]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
BIAS_OPTIONS = [(0, 0.0), (14, 0.5), (14, 1.0), (28, 0.5), (28, 1.0)]
import os
import sys
N_MODELS = int(sys.argv[1]) if len(sys.argv) > 1 else 8          # 씨드만 다른 LSTM 몇 개를 평균할지 (4개보다 8개가 조금 나았음)
_T = "" if TARGET == "pm25" else "_pm10"
MODEL_FILES = ([f"results/week_model_wxn{_T}.pt"] + [f"results/week_model_wxn{_T}_s{i}.pt" for i in range(1, N_MODELS)])
OUT_TAG = ("" if N_MODELS == 8 else f"_n{N_MODELS}") + _T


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


MODELS = []
for mf in MODEL_FILES:
    ck = torch.load(mf, map_location="cpu")
    m_ = WeekLSTMWx(len(ck["features"]), ck["hidden"], LEAD * len(ck["w_mu"]), LEAD)
    m_.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("cls.")})
    m_.eval()
    MODELS.append(m_)
FEATS, DIN = ck["features"], ck["days_in"]
mu, sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)
TI = FEATS.index(TARGET)
w_mu, w_sd = np.array(ck["w_mu"], np.float32), np.array(ck["w_sd"], np.float32)

# ---------------------------------------------------------------
# 1) LSTM 예보 (2022-08 ~ 2024-12)
# ---------------------------------------------------------------
arch = daily_weather(pd.read_csv("data/raw/weather_archive.csv", encoding="utf-8-sig"))
P = prevruns_daily(pd.read_csv("data/raw/weather_prevruns.csv", encoding="utf-8-sig"))
pool = arch.index[arch.index >= "2025-01-01"]
ERR = {k: ((v.reindex(pool) - arch.reindex(pool)) / w_sd).dropna().values.astype(np.float32) for k, v in P.items()}


def build(csv, start):
    """기준일마다 LSTM 4개 평균 예보와 2단계 입력(관측·날씨)을 만든다"""
    df = pd.read_csv(csv, encoding="utf-8-sig", parse_dates=["time"])
    df = df[df["time"] > start].reset_index(drop=True)
    df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
    df = df[df.groupby("day")["time"].transform("size") == 24].reset_index(drop=True)
    days = list(df["day"].unique())
    nd = len(days)
    H = ((df[FEATS].values.astype(np.float32) - mu) / sd).reshape(nd, 24, len(FEATS))
    if TARGET == "pm25":
        miss = df["pm25_missing"]
    elif "pm10_missing" in df:
        miss = df["pm10_missing"]
    else:
        m10 = pd.read_csv("data/processed/모현동_pm10_missing.csv", encoding="utf-8-sig", parse_dates=["time"])
        miss = df["time"].map(m10.set_index("time")["pm10_missing"]).fillna(1).astype(int)
    real = df[TARGET].where(miss == 0)
    dmean = real.groupby(df["day"]).mean().values
    dok = ((miss == 0).groupby(df["day"]).sum() >= 18).values
    dfill = 1 - (miss == 0).groupby(df["day"]).sum().values / 24
    raw_pm = df[TARGET].values.reshape(nd, 24)
    raw_bn = df["pm25_baengnyeong"].values.reshape(nd, 24)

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
            wraw, src = fp, "prevruns"
        else:
            fa = arch.reindex(tg).values
            if np.isnan(fa).any():
                continue
            wraw = fa + np.stack([ERR[k + 1][rng.integers(len(ERR[k + 1]))] for k in range(LEAD)]) * w_sd
            src = "archive+err"
        f = ((wraw - w_mu) / w_sd).astype(np.float32).reshape(1, -1)
        x = H[i - DIN + 1:i + 1].reshape(-1, len(FEATS))
        with torch.no_grad():
            p = np.mean([m_(torch.tensor(x[None]), torch.tensor(f)).numpy()[0] for m_ in MODELS], axis=0) * sd[TI] + mu[TI]
        for k in range(LEAD):
            t = tg[k]
            recs.append({"base_day": b, "lead": k + 1, "target_day": t,
                         "actual": dmean[i + k + 1] if dok[i + k + 1] else np.nan, "base_pred": float(p[k]),
                         "obs_base": float(raw_pm[i].mean()), "obs_last6": float(raw_pm[i, -6:].mean()),
                         "base_C": float(raw_pm[i - DIN + 1:i + 1].mean()),
                         "bn_base": float(raw_bn[i].mean()), "bn_last6": float(raw_bn[i, -6:].mean()),
                         "wx_wind": float(wraw[k, 5]), "wx_u": float(wraw[k, 6]), "wx_v": float(wraw[k, 7]),
                         "wx_rain": float(wraw[k, 2]), "wx_humid": float(wraw[k, 1]),
                         "doy_sin": float(np.sin(2 * np.pi * t.dayofyear / 365.25)),
                         "doy_cos": float(np.cos(2 * np.pi * t.dayofyear / 365.25)), "wx_src": src})
    return pd.DataFrame(recs)


R0 = build("data/processed/모현동_near_clean.csv", "2022-07-20")
RR = build("data/processed/모현동_recent_near_clean.csv", "2026-08-01")
RR = RR[RR.wx_src == "prevruns"]
print(f"    최근 기간 {RR.base_day.nunique()}개 기준일 ({RR.base_day.min().date()} ~ {RR.base_day.max().date()})")
print(f"[1] LSTM {len(MODELS)}개 평균 예보 {R0.base_day.nunique()}개 기준일")

# ---------------------------------------------------------------
# 2) CAMS 하루 평균 + 입력 묶음
# ---------------------------------------------------------------
c = pd.read_csv("data/raw/cams.csv", encoding="utf-8-sig")
c["day"] = pd.to_datetime(c["time"]).dt.normalize()
CAMS = c.groupby(["point", "day"])[["pm2_5", "pm10", "dust", "aerosol_optical_depth"]].mean().unstack(0)
CAMS.columns = [f"cams_{v}_{p}" for v, p in CAMS.columns]
points = sorted(c["point"].unique())
print(f"[2] CAMS 지점: {', '.join(points)}")

BASE_X = ["base_pred", "obs_base", "wx_wind", "wx_u", "wx_v", "wx_rain", "wx_humid", "doy_sin", "doy_cos"]
CMAIN = "cams_pm2_5" if TARGET == "pm25" else "cams_pm10"
SETS = {"기본": BASE_X + [f"{CMAIN}_iksan", f"{CMAIN}_yellowsea", "cams_dust_iksan",
                         "cams_aerosol_optical_depth_iksan", "cams_base"]}
extra_pts = [p for p in ["baengnyeong", "qingdao", "beijing", "shanghai"] if p in points]
if extra_pts:
    SETS["확장"] = SETS["기본"] + [f"cams_pm2_5_{p}" for p in extra_pts] + ["obs_last6", "bn_base", "bn_last6"]
# 바람 방향에 따른 유입: 상류 지점 농도 × 그쪽에서 부는 바람 세기 (선형식은 이런 곱을 스스로 못 만든다)
#   서풍 세기 = max(u, 0), 북풍 세기 = max(-v, 0)   (u>0 서쪽에서, v<0 북쪽에서 부는 바람)
FLOW = {"flow_qingdao_w": ("cams_pm2_5_qingdao", "w"), "flow_yellowsea_w": ("cams_pm2_5_yellowsea", "w"),
        "flow_beijing_n": ("cams_pm2_5_beijing", "n"), "flow_baengnyeong_n": ("cams_pm2_5_baengnyeong", "n")}
if all(f"cams_pm2_5_{p}" in CAMS for p in ["qingdao", "beijing", "baengnyeong"]):
    SETS["바람×상류"] = SETS["기본"] + list(FLOW)
CAMS_COLS = sorted({cc for s_ in SETS.values() for cc in s_ if cc.startswith("cams_") and cc != "cams_base"}
                   | {v[0] for v in FLOW.values() if v[0] in CAMS})


def with_cams(r, max_lead):
    r = r.copy()
    cday = r["base_day"] + pd.to_timedelta(np.minimum(r["lead"], max_lead), unit="D")
    for col in CAMS_COLS:
        r[col] = CAMS[col].reindex(cday).values
    r["cams_base"] = CAMS[f"{CMAIN}_iksan"].reindex(r["base_day"]).values
    for name, (col, d) in FLOW.items():
        if col in r:
            r[name] = r[col] * (np.maximum(r["wx_u"], 0) if d == "w" else np.maximum(-r["wx_v"], 0))
    return r


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 15)))


def roll_fix(r, col, n, strength):
    if n == 0:
        return r[col].values
    r = r.copy()
    r["err"] = r[col] - r["actual"]
    out = []
    for row in r.itertuples():
        issue = row.base_day + pd.Timedelta(days=1)
        past = r[(r.lead == row.lead) & (r.target_day < issue) & (r.target_day >= issue - pd.Timedelta(days=n))
                 & r.err.notna()]
        out.append(max(getattr(row, col) - (strength * past.err.mean() if len(past) >= 5 else 0), 0))
    return np.array(out)


def choose(max_lead):
    """2023년 석 달씩 3번 검증해서 입력 묶음, 며칠 뒤별 섞는 비율, 보정 방식을 고른다."""
    R = with_cams(R0, max_lead)
    fit = R[R.target_day <= FIT_END]
    # 입력 묶음별, 며칠 뒤별 검증 예측 모으기
    oof = {}
    for sname, cols in SETS.items():
        parts = []
        for tr_end, va_end in FOLDS:
            tr = fit[fit.target_day <= tr_end].dropna(subset=cols + ["actual"])
            va = fit[(fit.target_day > tr_end) & (fit.target_day <= va_end)].dropna(subset=cols)
            for k in range(1, LEAD + 1):
                a, v = tr[tr.lead == k], va[va.lead == k].copy()
                if len(a) < 50 or v.empty:
                    continue
                v["stack"] = np.clip(ridge().fit(a[cols], a.actual).predict(v[cols]), 0, None)
                parts.append(v)
        oof[sname] = pd.concat(parts)

    def mae(d, col):
        d = d.dropna(subset=["actual"])
        return float((d[col] - d.actual).abs().mean())

    # 입력 묶음: 며칠 뒤 전체에서 '가장 좋은 섞는 비율'을 썼을 때의 평균으로 비교
    score = {}
    for sname, o in oof.items():
        s_ = []
        for k in range(1, LEAD + 1):
            d = o[o.lead == k]
            s_.append(min(mae(d.assign(bl=w * d["stack"] + (1 - w) * d["base_pred"]), "bl") for w in WEIGHTS))
        score[sname] = float(np.mean(s_))
    best_set = min(score, key=score.get)
    cols = SETS[best_set]

    # 섞는 비율과 보정 방식은 운영 시점에 가장 가까운 최근 기간(모델이 본 적 없는 2026년 가을)으로 고른다.
    # 2023년은 모델 치우침이 거의 없던 시기라 보정의 필요를 제대로 보여 주지 못했다.
    full = fit.dropna(subset=cols + ["actual"])
    o = with_cams(RR, max_lead).dropna(subset=cols).copy()
    o["stack"] = np.nan
    for k in range(1, LEAD + 1):
        a = full[full.lead == k]
        idx = o.lead == k
        o.loc[idx, "stack"] = np.clip(ridge().fit(a[cols], a.actual).predict(o.loc[idx, cols]), 0, None)
    o = o.sort_values(["base_day", "lead"])
    combo = {}
    for n, st in BIAS_OPTIONS:
        for w in WEIGHTS:
            oo = o.copy()
            oo["bl"] = w * oo["stack"] + (1 - w) * oo["base_pred"]
            oo["fx"] = roll_fix(oo, "bl", n, st)
            for k in range(1, LEAD + 1):
                combo[(n, st, w, k)] = mae(oo[oo.lead == k], "fx")
    # 보정 방식은 며칠 뒤 전체 공통, 섞는 비율은 며칠 뒤별
    bsc = {}
    for n, st in BIAS_OPTIONS:
        bsc[(n, st)] = float(np.mean([min(combo[(n, st, w, k)] for w in WEIGHTS) for k in range(1, LEAD + 1)]))
    best_bias = min(bsc, key=bsc.get)
    wts = {k: min(WEIGHTS, key=lambda w: combo[(best_bias[0], best_bias[1], w, k)]) for k in range(1, LEAD + 1)}
    # 참고: 2023년 검증으로 골랐다면
    o23 = oof[best_set]
    wts23 = {k: min(WEIGHTS, key=lambda w: mae(o23[o23.lead == k].assign(
        bl=w * o23[o23.lead == k]["stack"] + (1 - w) * o23[o23.lead == k]["base_pred"]), "bl")) for k in range(1, LEAD + 1)}
    if False:
        pass
    print(f"\n[3] CAMS {max_lead}일 뒤까지")
    print("    입력 묶음 (2023년 석 달씩 3번 검증 MAE): " + ", ".join(f"{n} {v:.2f}" for n, v in score.items()) + f" → {best_set}")
    print(f"    아래는 최근 기간({o.base_day.min().date()} ~ {o.base_day.max().date()}, {o.base_day.nunique()}개 기준일)으로 고름")
    print("    섞는 비율(2단계 몫): " + " ".join(f"{k}일 {w:.2f}" for k, w in wts.items())
          + "   [참고: 2023년으로 골랐다면 " + " ".join(f"{w:.2f}" for w in wts23.values()) + "]")
    print("    보정: " + ", ".join(f"{'없음' if n == 0 else f'{n}일×{st:g}'} {v:.2f}" for (n, st), v in bsc.items())
          + f" → {'없음' if best_bias[0] == 0 else f'{best_bias[0]}일×{best_bias[1]:g}'}")

    # 최종 계수: 2023-12 까지 전부로 학습
    coef = {}
    for k in range(1, LEAD + 1):
        if wts[k] == 0:
            continue
        a = full[full.lead == k]
        m = ridge().fit(a[cols], a.actual)
        sc_, rg = m.named_steps["standardscaler"], m.named_steps["ridgecv"]
        coef[str(k)] = {"cols": cols, "weight": wts[k], "mean": sc_.mean_.tolist(), "scale": sc_.scale_.tolist(),
                        "coef": rg.coef_.tolist(), "intercept": float(rg.intercept_), "alpha": float(rg.alpha_)}
    return {"cams_max_lead": max_lead, "set": best_set, "set_score": score, "bias_days": best_bias[0],
            "bias_strength": best_bias[1], "bias_score": {f"{n}x{st:g}": v for (n, st), v in bsc.items()},
            "leads": coef}, R


def apply(R, cfg):
    out = R["base_pred"].values.copy()
    for k, cf in cfg["leads"].items():
        idx = (R.lead == int(k)).values
        X = R.loc[idx, cf["cols"]].values
        ok = ~np.isnan(X).any(axis=1)
        z = (X[ok] - np.array(cf["mean"])) / np.array(cf["scale"])
        st = cf["intercept"] + z @ np.array(cf["coef"])
        sub = out[idx]
        sub[ok] = cf["weight"] * np.clip(st, 0, None) + (1 - cf["weight"]) * sub[ok]
        out[idx] = sub
    return np.clip(out, 0, None)


def grade(v):
    v = np.round(v)
    cut = [15, 35, 75] if TARGET == "pm25" else [30, 80, 150]     # 환경부 기준
    return np.select([v <= cut[0], v <= cut[1], v <= cut[2]], ["좋음", "보통", "나쁨"], "매우나쁨")


def report(r, cols, title):
    ok = r.dropna(subset=["actual"])
    print(f"\n{title}  (기준일 {ok.base_day.nunique()}개)")
    print(f"    {'':30s}" + "".join(f"{k}일 " for k in range(1, 8)) + "  평균  등급적중  나쁨 적중·헛경보·CSI")
    out = {}
    for name, c_ in cols.items():
        mae = [float((ok[ok.lead == k][c_] - ok[ok.lead == k].actual).abs().mean()) for k in range(1, 8)]
        acc = float((grade(ok[c_]) == grade(ok.actual)).mean())
        f, t = ok[c_] > BAD, ok.actual > BAD
        h, mi, fa = int((f & t).sum()), int((~f & t).sum()), int((f & ~t).sum())
        print(f"    {name:30s}" + "".join(f"{x:3.1f} " for x in mae) + f" {np.mean(mae):4.2f}  {acc * 100:4.0f}%"
              f"    {h}/{h + mi} · {fa}건 · {h / max(h + mi + fa, 1):.2f}")
        out[name] = {"mae": [round(x, 2) for x in mae], "grade_acc": round(acc, 3), "bad_hit": h,
                     "bad_total": h + mi, "false_alarm": fa}
    return out


cfgs, res = {}, {}
for ml in (4, 5):
    cfg, R = choose(ml)
    cfgs[f"m{ml}"] = cfg
    te = R[(R.base_day >= "2024-01-19") & (R.wx_src == "prevruns")].copy()
    te["final"] = apply(te, cfg)
    te["final_fix"] = roll_fix(te, "final", cfg["bias_days"], cfg["bias_strength"])
    te["base_fix"] = roll_fix(te, "base_pred", 28, 1.0)
    res[f"m{ml}"] = report(te, {f"LSTM {N_MODELS}개 + 28일 보정 (CAMS 없이)": "base_fix", "2단계 (보정 전)": "final",
                                "2단계 + 보정 (최종)": "final_fix", "최근 7일 평균 유지": "base_C"},
                           f"[4] 2024년 테스트, CAMS {ml}일 뒤까지")
    # 최근 기간(2026년 가을)에도 같은 계수로 적용 (섞는 비율·보정 방식을 고를 때 본 기간이라 조금 유리)
    rr = with_cams(RR, ml).copy()
    rr["final"] = apply(rr, cfg)
    rr = rr.sort_values(["base_day", "lead"])
    rr["final_fix"] = roll_fix(rr, "final", cfg["bias_days"], cfg["bias_strength"])
    res[f"m{ml}_recent"] = report(rr, {f"LSTM {N_MODELS}개만": "base_pred", "최종": "final_fix",
                                       "최근 7일 평균 유지": "base_C"},
                                  f"[5] 최근 기간 {rr.base_day.min().date()} ~ {rr.base_day.max().date()}, CAMS {ml}일 뒤까지")
    rr.to_csv(f"results/stack_cams_recent_m{ml}{OUT_TAG}.csv", index=False, encoding="utf-8-sig")
    te.to_csv(f"results/stack_cams_test2024_m{ml}{OUT_TAG}.csv", index=False, encoding="utf-8-sig")
    if ml == 4:
        te4 = te

json.dump({"models": MODEL_FILES, "target": TARGET, "sets": {"m4": cfgs["m4"], "m5": cfgs["m5"]},
           "note": "최종 = w × (intercept + coef·(x-mean)/scale) + (1-w) × LSTM. 그날 CAMS가 5일 뒤까지 꽉 차면 m5, 아니면 m4"},
          open(f"results/stack_cams_coef{OUT_TAG}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(res, open(f"results/stack_cams{OUT_TAG}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# 페이지 정확도 표 (새벽 예보 기준인 m4로 보수적으로)
if TARGET == "pm25":
    near = pd.read_csv("results/week_test_predictions_near.csv", parse_dates=["base_day"])[["base_day", "lead", "lstm", "base_C"]]
    pa = te4.drop(columns=["base_C"]).merge(near, on=["base_day", "lead"], how="left").dropna(subset=["actual"])
    page_rows = [(f"LSTM {N_MODELS}개 + 날씨 + CAMS + 최근 오차 보정 (이 페이지)", "final_fix"),
                 ("LSTM + 날씨 + 최근 오차 보정", "base_fix"), ("LSTM, 날씨 없이", "lstm"), ("최근 7일 평균 유지", "base_C")]
else:
    pa = te4.dropna(subset=["actual"])
    page_rows = [(f"LSTM {N_MODELS}개 + 날씨 + CAMS + 최근 오차 보정 (이 페이지)", "final_fix"),
                 ("LSTM + 날씨 + 최근 오차 보정", "base_fix"), ("최근 7일 평균 유지", "base_C")]
rows = {}
for name, c_ in page_rows:
    rows[name] = [round(float((pa[pa.lead == k][c_] - pa[pa.lead == k].actual).abs().mean()), 2) for k in range(1, 8)]
json.dump({"period": "2024-01-20 ~ 2024-12-31", "base_days": int(pa.base_day.nunique()), "rows": rows,
           "note": "그때 실제로 나왔던 날씨 예보를 넣어 잰 오차. CAMS는 지난 기간 자료라 2일 뒤 이후는 실제보다 조금 유리할 수 있음. "
                   "새벽 예보 기준(CAMS 4일 뒤까지)"},
          open(f"results/page_accuracy{OUT_TAG}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n저장: results/stack_cams_coef.json, stack_cams.json, stack_cams_test2024_m4/m5.csv, page_accuracy.json")
