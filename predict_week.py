# predict_week.py
# 학습된 주간 모델로 7일 예보를 내고, 웹페이지가 읽는 docs/forecast.json 을 만든다.
#
#   python predict_week.py data/processed/모현동_10y_clean.csv --base 2024-12-24
#       → 2024-12-24까지 자료로 12-25 ~ 12-31 예보 (실제값도 같이 저장돼 비교 가능)
#   python predict_week.py data/processed/모현동_recent_clean.csv
#       → 자료의 마지막 날을 기준으로 앞으로 7일 예보 (update_forecast.py가 부른다)
#
#   python predict_week.py <csv> --weather data/raw/weather_forecast.csv
#       → 날씨 모델(train_week_wx.py)일 때는 앞으로 7일 날씨 예보가 필요하다
#
# 필요한 것: results/week_model_wxn.pt, results/week_metrics_wxn.json (train_week_wx.py --noise)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("csv", help="prepare.py 형식의 시간별 csv")
ap.add_argument("--base", default=None,
                help="기준일 YYYY-MM-DD (기본: 한국 시각으로 어제 → 예보는 오늘부터 7일)")
ap.add_argument("--today", default=None, help="시험용: 오늘 날짜를 이 값으로 본다")
ap.add_argument("--model", default="results/week_model_wxn.pt")
ap.add_argument("--metrics", default="results/week_metrics_wxn.json")
ap.add_argument("--weather", default=None, help="날씨 시간별 csv (예보 또는 과거 실제). 날씨 모델일 때 필요")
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


USE_WX = bool(ck.get("weather"))
if USE_WX:
    w_mu, w_sd = np.array(ck["w_mu"], np.float32), np.array(ck["w_sd"], np.float32)
    model = WeekLSTMWx(len(FEATURES), ck["hidden"], LEAD * len(w_mu), LEAD)
else:
    model = WeekLSTM(len(FEATURES), ck["hidden"], LEAD)
model.load_state_dict(ck["state"])
model.eval()

# ---------------------------------------------------------------
# 입력 7일 고르기
# ---------------------------------------------------------------
df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"])

if args.base:
    base = pd.Timestamp(args.base)
else:
    today = (pd.Timestamp(args.today) if args.today
             else pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).normalize())
    base = today - pd.Timedelta(days=1)

# 입력 7일 = 기준일 6일 전 01시 ~ 기준일 24시(다음날 00시).
# 아직 안 올라온 시각(예: 자정 직후의 마지막 몇 시간)은 직전 값으로 채우고 결측으로 표시한다.
hours = pd.date_range(base - pd.Timedelta(days=DAYS_IN - 1) + pd.Timedelta(hours=1),
                      base + pd.Timedelta(days=1), freq="h")
win = df.set_index("time").sort_index()
have = win.index.intersection(hours)
if len(have) < len(hours) * 0.8:
    raise SystemExit(f"기준일 {base.date()} 앞 7일 자료가 너무 적습니다 ({len(have)}/{len(hours)}시간). "
                     "자료를 다시 받아 주세요.")
added = len(hours) - len(have)
win = win.reindex(win.index.union(hours)).sort_index().ffill().loc[hours]
win.loc[~win.index.isin(have), "pm25_missing"] = 1
win["hour"] = win.index.hour
win["dow"] = win.index.dayofweek
win = win.reset_index().rename(columns={"index": "time"})
if added:
    print(f"아직 없는 {added}시간은 직전 값으로 채웠습니다")
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
need = pd.date_range(base - pd.Timedelta(days=DAYS_IN - 1), base, freq="D")
x = (win[FEATURES].values.astype(np.float32) - mu) / sd
with torch.no_grad():
    if USE_WX:
        from weather_feat import daily_weather
        if not args.weather:
            raise SystemExit("날씨 모델입니다. --weather 로 앞으로 7일 날씨 예보 csv를 주세요.")
        wd = daily_weather(pd.read_csv(args.weather, encoding="utf-8-sig"))
        tgt = pd.date_range(base + pd.Timedelta(days=1), periods=LEAD, freq="D")
        f = wd.reindex(tgt)
        if f.isna().any().any():
            miss = [d.date() for d in tgt[f.isna().any(axis=1).values]]
            print(f"  ! 날씨 예보가 없는 날 {miss}: 평년 수준(학습 평균)으로 대신합니다")
        f = ((f.values - w_mu) / w_sd)
        f = np.nan_to_num(f).astype(np.float32).reshape(1, -1)
        print("날씨 예보 (하루 평균 풍속 m/s, 강수 mm): "
              + ", ".join(f"{d.month}/{d.day} {wd.at[d, 'wind']:.1f}/{wd.at[d, 'rain']:.0f}"
                          for d in tgt if d in wd.index))
        pred = model(torch.tensor(x[None]), torch.tensor(f)).numpy()[0] * sd[0] + mu[0]
    else:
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
    if "rows_2024" in m:            # 날씨 모델: 그때 실제로 나온 날씨 예보로 잰 결과
        cmp_path = Path("results/week_compare_wx.json")
        rows = (json.load(open(cmp_path, encoding="utf-8"))["rows_2024_mean"]
                if cmp_path.exists() else m["rows_2024"])
        label = {"+ 날씨: 그때 나온 예보 (현실)": "LSTM + 날씨 예보 (이 페이지)",
                 "주변 측정소 모델(날씨 없음)": "LSTM, 날씨 없이",
                 "최근 7일 평균 유지": "최근 7일 평균 유지"}
        accuracy = {
            "test_period": "2024-01-20 ~ 2024-12-31",
            "test_samples": m.get("n_2024"),
            "rows": [{"name": label[k], "mae": rows[k], "me": k.startswith("+ 날씨: 그때")}
                     for k in label if k in rows],
            "note": "그때 실제로 나왔던 날씨 예보를 넣어 잰 오차" + (" (씨드 4개 평균)" if cmp_path.exists() else ""),
            "data_period": f'{m["train_period"].split(" ~ ")[0]} ~ {m["test_period"].split(" ~ ")[1]}',
            "train_samples": m["samples"]["train"],
        }
    else:
        accuracy = {
            "test_period": m["test_period"],
            "test_samples": m["samples"]["test"],
            "rows": [{"name": k, "mae": v, "me": k == "LSTM"} for k, v in m["lead_mae"].items()],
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
    "generated_at": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M"),
    "daily": daily,
    "accuracy": accuracy,
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(f"저장: {args.out}")
