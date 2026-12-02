# recent_hindcast.py
# 최근 자료로 '그날 예보했다면 뭐라고 했을지'를 하루씩 다시 내 본다.
# 페이지와 같은 순서: LSTM 4개 평균 → CAMS 2단계(data/raw/cams.csv) → 최근 28일 오차 보정.
# validate_recent.py 와 달리 7일이 다 지나지 않은 기준일도 남겨서, 최근 날짜까지 비교할 수 있다.
#
#   python update_forecast.py     (최근 3개월 자료 받기 → data/processed/모현동_recent_near_clean.csv)
#   python recent_hindcast.py        (새벽 예보 조건: CAMS 4일 뒤까지)
#   python recent_hindcast.py m5     (아침 이후 조건: CAMS 5일 뒤까지)
#   → results/recent_hindcast.csv  (base_day, lead, target_day, actual, lstm, stack, lstm_fix=최종)
#
# 날씨는 그때 나온 k일 전 예보(data/raw/weather_prevruns.csv)를 쓴다.

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from weather_feat import prevruns_daily

import json as _json
MODELS = _json.load(open("results/stack_cams_coef.json", encoding="utf-8"))["models"]   # 2단계와 같은 LSTM 묶음
CAMS = "data/raw/cams.csv"
CSV = "data/processed/모현동_recent_near_clean.csv"
PREV = "data/raw/weather_prevruns.csv"
BIAS_MIN = 5
import sys
FORCE_SET = sys.argv[1] if len(sys.argv) > 1 else "m4"   # 새벽 예보 조건(m4)으로 맞춰 보기가 기본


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


ck = torch.load(MODELS[0], map_location="cpu")
feats, LEAD, DIN = ck["features"], ck["lead"], ck["days_in"]
mu, sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)
w_mu, w_sd = np.array(ck["w_mu"], np.float32), np.array(ck["w_sd"], np.float32)
nets = []
for mf in MODELS:
    c_ = torch.load(mf, map_location="cpu")
    n_ = WeekLSTMWx(len(feats), c_["hidden"], LEAD * len(w_mu), LEAD)
    n_.load_state_dict({k: v for k, v in c_["state"].items() if not k.startswith("cls.")})
    n_.eval()
    nets.append(n_)
from stack_apply import Stacker, obs_features
HOURLY = None
P = prevruns_daily(pd.read_csv(PREV, encoding="utf-8-sig"))

df = pd.read_csv(CSV, encoding="utf-8-sig", parse_dates=["time"])
hourly = df.set_index("time").sort_index()
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
real = df["pm25"].where(df["pm25_missing"] == 0)
dmean = real.groupby(df["day"]).mean()
dcnt = (df["pm25_missing"] == 0).groupby(df["day"]).sum()
days = sorted(df["day"].unique())

recs = []
for b in days:
    hours = pd.date_range(b - pd.Timedelta(days=DIN - 1) + pd.Timedelta(hours=1), b + pd.Timedelta(days=1), freq="h")
    if len(hourly.index.intersection(hours)) < len(hours):
        continue
    w = hourly.loc[hours].copy()
    w["hour"], w["dow"] = w.index.hour, w.index.dayofweek
    x = (w[feats].values.astype(np.float32) - mu) / sd
    tgt = pd.date_range(b + pd.Timedelta(days=1), periods=LEAD, freq="D")
    fr = np.stack([P[k + 1].reindex([t]).values[0] for k, t in enumerate(tgt)])
    if np.isnan(fr).any():
        continue
    f = np.nan_to_num((fr - w_mu) / w_sd).astype(np.float32).reshape(1, -1)
    with torch.no_grad():
        p = np.mean([n_(torch.tensor(x[None]), torch.tensor(f)).numpy()[0] for n_ in nets], axis=0) * sd[0] + mu[0]
    stk = Stacker("results/stack_cams_coef.json", CAMS, b)   # 그날 기준으로 m4/m5 (지난 기간 자료는 보통 m5)
    if FORCE_SET:
        stk.c = stk.all["sets"][FORCE_SET]
        stk.max_lead, stk.bias_days, stk.bias_strength = stk.c["cams_max_lead"], stk.c["bias_days"], stk.c["bias_strength"]
    BIAS = (stk.bias_days, stk.bias_strength)
    ps, used = stk.predict(b, p, fr, obs_features(hourly, b))
    for k, t in enumerate(tgt):
        a = float(dmean[t]) if t in dcnt.index and dcnt[t] >= 18 else np.nan
        recs.append({"base_day": b, "lead": k + 1, "target_day": t, "actual": a, "lstm": float(p[k]),
                     "stack": float(ps[k]), "stack_used": used[k]})
r = pd.DataFrame(recs)

# 최근 28일 오차 보정 (예보하는 날 이미 결과를 아는 것만)
r["err"] = r["stack"] - r["actual"]
fix = []
for row in r.itertuples():
    issue = row.base_day + pd.Timedelta(days=1)
    past = r[(r.lead == row.lead) & (r.target_day < issue) & (r.target_day >= issue - pd.Timedelta(days=BIAS[0]))
             & r.err.notna()]
    fix.append(max(row.stack - (BIAS[1] * past.err.mean() if BIAS[0] and len(past) >= BIAS_MIN else 0), 0))
r["lstm_fix"] = fix
r = r.drop(columns="err").round(1)
r.to_csv("results/recent_hindcast.csv", index=False, encoding="utf-8-sig")
ok = r.dropna(subset=["actual"])
print(f"기준일 {r.base_day.nunique()}개, 맞힐 날짜 {ok.target_day.min().date()} ~ {ok.target_day.max().date()}")
for c in ["lstm_fix", "stack", "lstm"]:
    print(f"  {c:9s} MAE " + " ".join(f"{(ok[ok.lead == k][c] - ok[ok.lead == k].actual).abs().mean():4.1f}" for k in range(1, 8)))
print("저장: results/recent_hindcast.csv")
