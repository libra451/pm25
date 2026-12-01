# predict_week.py
# 학습된 주간 모델로 7일 예보를 내고, 웹페이지가 읽는 docs/forecast.json 을 만든다.
#
#   python predict_week.py data/processed/모현동_10y_clean.csv --base 2024-12-24
#       → 2024-12-24까지 자료로 12-25 ~ 12-31 예보 (실제값도 같이 저장돼 비교 가능)
#   python predict_week.py data/processed/모현동_recent_clean.csv
#       → 자료의 마지막 날을 기준으로 앞으로 7일 예보 (update_forecast.py가 부른다)
#
# 필요한 것: train_week.py 가 만든 results/week_model.pt, results/week_metrics.json

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("csv", help="prepare.py 형식의 시간별 csv")
ap.add_argument("--base", default=None, help="기준일 YYYY-MM-DD (기본: 자료의 마지막 온전한 날)")
ap.add_argument("--model", default="results/week_model_near.pt")
ap.add_argument("--metrics", default="results/week_metrics_near.json")
ap.add_argument("--station", default="모현동")
ap.add_argument("--out", default="docs/forecast.json")
args = ap.parse_args()

ck = torch.load(args.model, map_location="cpu")
FEATURES, LEAD, DAYS_IN = ck["features"], ck["lead"], ck["days_in"]
mu, sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)


class WeekLSTM(nn.Module):
    def __init__(self, n_feat, hidden, lead):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, lead)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :]))


model = WeekLSTM(len(FEATURES), ck["hidden"], LEAD)
model.load_state_dict(ck["state"])
model.eval()

# ---------------------------------------------------------------
# 입력 7일 고르기
# ---------------------------------------------------------------
df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"])
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
counts = df.groupby("day").size()
full = counts[counts == 24].index

base = pd.Timestamp(args.base) if args.base else full.max()
need = pd.date_range(base - pd.Timedelta(days=DAYS_IN - 1), base, freq="D")
missing = [d.date() for d in need if d not in full]
if missing:
    raise SystemExit(f"기준일 {base.date()} 앞 7일 중 24시간이 다 없는 날이 있습니다: {missing}")

win = df[df["day"].isin(need)].sort_values("time")
x = (win[FEATURES].values.astype(np.float32) - mu) / sd
with torch.no_grad():
    pred = model(torch.tensor(x[None])).numpy()[0] * sd[0] + mu[0]
pred = np.clip(pred, 0, None)

recent_real = win["pm25"].where(win["pm25_missing"] == 0)
print(f"입력: {need[0].date()} ~ {base.date()}  (그 7일 실제 평균 {recent_real.mean():.1f} ㎍/㎥)")

# 예보 날짜에 실제 측정이 있으면 같이 넣는다 (지난 기간으로 시연할 때 비교용)
real = df["pm25"].where(df["pm25_missing"] == 0)
day_mean = real.groupby(df["day"]).mean()
day_cnt = (df["pm25_missing"] == 0).groupby(df["day"]).sum()

daily = []
for k in range(LEAD):
    d = base + pd.Timedelta(days=k + 1)
    item = {"date": d.strftime("%Y-%m-%d"), "pm25": round(float(pred[k]), 1)}
    if d in day_cnt.index and day_cnt[d] >= 18:
        item["actual"] = round(float(day_mean[d]), 1)
    daily.append(item)
    print(f"  {item['date']}  예보 {item['pm25']:5.1f}"
          + (f"   실제 {item['actual']:5.1f}" if "actual" in item else ""))

# ---------------------------------------------------------------
# 정확도 (train_week.py 의 테스트 결과를 그대로 옮긴다)
# ---------------------------------------------------------------
accuracy = None
if Path(args.metrics).exists():
    m = json.load(open(args.metrics, encoding="utf-8"))
    accuracy = {
        "test_period": m["test_period"],
        "test_samples": m["samples"]["test"],
        "rows": [{"name": k, "mae": v} for k, v in m["lead_mae"].items()],
        "data_period": f'{m["train_period"].split(" ~ ")[0]} ~ {m["test_period"].split(" ~ ")[1]}',
        "train_samples": m["samples"]["train"],
    }

# 가장 최근 실제 측정값 (화면 위쪽 "지금" 표시용)
last = df[df["pm25_missing"] == 0].sort_values("time").iloc[-1]
current = {"time": last["time"].strftime("%Y-%m-%d %H:%M"), "pm25": round(float(last["pm25"]), 1),
           "pm10": round(float(last["pm10"]), 1)}
print(f"가장 최근 측정: {current['time']}  PM2.5 {current['pm25']}  PM10 {current['pm10']}")

out = {
    "is_sample": False,
    "current": current,
    "station": args.station,
    "base_date": base.strftime("%Y-%m-%d"),
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "daily": daily,
    "accuracy": accuracy,
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"저장: {args.out}")
