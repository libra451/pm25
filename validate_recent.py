# validate_recent.py
# 모델이 한 번도 보지 않은 최근 3개월(실시간 자료)로 예보가 얼마나 맞는지 확인한다.
#
#   python fetch_weather.py      (그때 나온 날씨 예보를 최신으로 받기)
#   python validate_recent.py
#   → results/recent_validation.json, results/recent_validation.csv
#
# 방법: 최근 3개월 안에서 기준일을 하루씩 옮겨 가며, 그날까지 7일로 다음 7일을 예보하고
#       실제 하루 평균과 비교한다. 비교용 단순 방법 2개도 같이 계산한다.
# 주의: 실시간 자료는 아직 확정 전이라 나중에 값이 조금 바뀔 수 있다.

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from airkorea_api import fetch_all

MODEL = "results/week_model_wxn.pt"
PREV = "data/raw/weather_prevruns.csv"     # fetch_weather.py 로 받은 '그때 나온 날씨 예보'



class WeekLSTM(nn.Module):
    def __init__(self, n_feat, hidden, lead):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, lead)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :]))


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


def evaluate(df, ck):
    feats, lead, din = ck["features"], ck["lead"], ck["days_in"]
    mu, sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)
    use_wx = bool(ck.get("weather"))
    if use_wx:
        from weather_feat import prevruns_daily
        w_mu, w_sd = np.array(ck["w_mu"], np.float32), np.array(ck["w_sd"], np.float32)
        P = prevruns_daily(pd.read_csv(PREV, encoding="utf-8-sig"))
        model = WeekLSTMWx(len(feats), ck["hidden"], lead * len(w_mu), lead)
    else:
        model = WeekLSTM(len(feats), ck["hidden"], lead)
    model.load_state_dict(ck["state"])
    model.eval()

    df = df.reset_index()
    df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
    df = df[df.groupby("day")["time"].transform("size") == 24]
    days = sorted(df["day"].unique())
    real = df["pm25"].where(df["pm25_missing"] == 0)
    dmean = real.groupby(df["day"]).mean()
    dcnt = (df["pm25_missing"] == 0).groupby(df["day"]).sum()
    din_mean = df.groupby("day")["pm25"].mean()

    recs = []
    for i in range(din - 1, len(days) - lead):
        b = days[i]
        need = pd.date_range(b - pd.Timedelta(days=din - 1), b, freq="D")
        tgt = pd.date_range(b + pd.Timedelta(days=1), b + pd.Timedelta(days=lead), freq="D")
        if not all(d in din_mean.index for d in need) or not all(d in din_mean.index for d in tgt):
            continue
        win = df[df["day"].isin(need)].sort_values("time")
        x = (win[feats].values.astype(np.float32) - mu) / sd
        with torch.no_grad():
            if use_wx:
                # k일 뒤 날씨 ← k일 전에 나온 예보 (그날 실제로 쓸 수 있던 것보다 조금 오래된 예보)
                f = np.stack([P[k + 1].reindex([t]).values[0] for k, t in enumerate(tgt)])
                if np.isnan(f).any():
                    continue
                f = ((f - w_mu) / w_sd).astype(np.float32).reshape(1, -1)
                p = model(torch.tensor(x[None]), torch.tensor(f)).numpy()[0] * sd[0] + mu[0]
            else:
                p = model(torch.tensor(x[None])).numpy()[0] * sd[0] + mu[0]
        a = float(din_mean[b])
        c = float(din_mean[need].mean())
        for k, t in enumerate(tgt):
            if dcnt[t] >= 18:
                recs.append({"base_day": b.date(), "lead": k + 1, "target_day": t.date(),
                             "actual": round(float(dmean[t]), 1), "lstm": round(float(p[k]), 1),
                             "base_A": round(a, 1), "base_C": round(c, 1)})
    return pd.DataFrame(recs)


if __name__ == "__main__":
    df, _ = fetch_all("3MONTH")
    ck = torch.load(MODEL, map_location="cpu")
    r = evaluate(df, ck)
    if r.empty:
        raise SystemExit("평가할 기준일이 없습니다. 받은 자료 기간을 확인하세요.")
    # 최근 28일 오차 보정 (예보하는 날 이미 결과를 아는 예보들의 평균 오차를 며칠 뒤별로 뺀다)
    r["target_day"] = pd.to_datetime(r["target_day"])
    r["base_day"] = pd.to_datetime(r["base_day"])
    r["err"] = r["lstm"] - r["actual"]
    fix = []
    for row in r.itertuples():
        issue = row.base_day + pd.Timedelta(days=1)
        past = r[(r.lead == row.lead) & (r.target_day < issue) & (r.target_day >= issue - pd.Timedelta(days=28))]
        fix.append(max(row.lstm - (past.err.mean() if len(past) >= 5 else 0), 0))
    r["lstm_fix"] = np.round(fix, 1)
    names = {"lstm_fix": "LSTM (최근 오차 보정, 페이지)", "lstm": "LSTM (보정 전)",
             "base_A": "오늘 평균 유지", "base_C": "최근 7일 평균 유지"}
    table = {names[c]: [round(float((r[r.lead == k][c] - r[r.lead == k]["actual"]).abs().mean()), 2)
                        for k in range(1, 8)] for c in names}
    bias = [round(float((r[r.lead == k]["lstm_fix"] - r[r.lead == k]["actual"]).mean()), 2) for k in range(1, 8)]
    period = f"{r['target_day'].min().date()} ~ {r['target_day'].max().date()}"
    n_base = r["base_day"].nunique()

    print(f"\n최근 자료 검증: 맞힌 날짜 {period}, 기준일 {n_base}개, MAE (㎍/㎥)")
    print(" " * 30 + "".join(f"{k}일뒤 " for k in range(1, 8)) + " 평균")
    for k, v in table.items():
        print(f"{k:28s}" + "".join(f"{x:5.1f} " for x in v) + f"{np.mean(v):5.1f}")
    print("보정 후 치우침(예측-실제): " + " ".join(f"{x:+.1f}" for x in bias))

    Path("results").mkdir(exist_ok=True)
    r.to_csv("results/recent_validation.csv", index=False, encoding="utf-8-sig")
    json.dump({"period": period, "base_days": n_base, "lead_mae": table, "lstm_bias": bias,
               "note": "실시간(확정 전) 자료 기준"},
              open("results/recent_validation.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("저장: results/recent_validation.json, results/recent_validation.csv")
