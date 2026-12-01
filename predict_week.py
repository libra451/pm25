# predict_week.py
# 학습된 주간 모델로 7일 예보를 내고, 웹페이지가 읽는 docs/forecast.json 을 만든다.
#
#   python predict_week.py <시간별 csv> --weather <날씨 예보 csv> [--prevruns <지난 날씨 예보 csv>]
#       update_forecast.py 가 부른다. 기준일은 한국 시각 어제 → 예보는 오늘부터 7일.
#   python predict_week.py data/processed/모현동_near_clean.csv --base 2024-12-24 --weather data/raw/weather_archive.csv
#       지난 기간으로 시연 (실제값도 같이 저장)
#
# 최근 오차 보정 (--prevruns 를 주면):
#   예보하는 날 이미 결과를 아는 지난 28일에 대해, 같은 모델로 그때 예보를 다시 내 보고
#   (날씨는 그때 나온 k일 전 예보) 며칠 뒤별 평균 오차를 구해 오늘 예보에서 뺀다.
#   과거 결과만 쓰므로 미래 정보가 들어가지 않는다.
#
# CAMS 2단계 (--cams 를 주면): LSTM 예보에 CAMS 대기질 예보를 더해 며칠 뒤별 선형식으로 최종값을 낸다
#   (계수: results/stack_cams_coef.json, stack_cams.py 가 만든다). CAMS 값이 없는 날은 LSTM 예보 그대로.
#
# 필요한 것: results/week_model_wxn.pt, results/week_metrics_wxn.json (train_week_wx.py --noise)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BIAS_DAYS = 28        # 최근 오차를 볼 기간
BIAS_MIN = 5          # 며칠 뒤별로 이만큼은 있어야 보정

ap = argparse.ArgumentParser()
ap.add_argument("csv", help="시간별 csv (pm25, pm10, o3, no2, pm25_missing, 주변 측정소 열)")
ap.add_argument("--base", default=None,
                help="기준일 YYYY-MM-DD (기본: 한국 시각으로 어제 → 예보는 오늘부터 7일)")
ap.add_argument("--today", default=None, help="시험용: 오늘 날짜를 이 값으로 본다")
ap.add_argument("--model", default="results/week_model_wxn.pt")
ap.add_argument("--metrics", default="results/week_metrics_wxn.json")
ap.add_argument("--weather", default=None, help="앞으로 7일 날씨 시간별 csv. 날씨 모델일 때 필요")
ap.add_argument("--prevruns", default=None, help="지난 날씨 예보(previous runs) csv. 주면 최근 오차 보정")
ap.add_argument("--cams", default=None, help="CAMS 대기질 예보 시간별 csv (지점 iksan, yellowsea)")
ap.add_argument("--stack", default="results/stack_cams_coef.json")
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
    from weather_feat import daily_weather, prevruns_daily
    w_mu, w_sd = np.array(ck["w_mu"], np.float32), np.array(ck["w_sd"], np.float32)
    model = WeekLSTMWx(len(FEATURES), ck["hidden"], LEAD * len(w_mu), LEAD)
else:
    model = WeekLSTM(len(FEATURES), ck["hidden"], LEAD)
model.load_state_dict(ck["state"])
model.eval()

# ---------------------------------------------------------------
# 자료
# ---------------------------------------------------------------
df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"])
hourly = df.set_index("time").sort_index()
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
real = df["pm25"].where(df["pm25_missing"] == 0)
day_mean = real.groupby(df["day"]).mean()
day_cnt = (df["pm25_missing"] == 0).groupby(df["day"]).sum()

if args.base:
    base = pd.Timestamp(args.base)
else:
    today = (pd.Timestamp(args.today) if args.today
             else pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).normalize())
    base = today - pd.Timedelta(days=1)


def input_window(b, strict=False):
    """기준일 b 앞 7일(168시간) 입력. 아직 없는 시각은 직전 값으로 채운다.
    strict 이면 하나라도 없을 때 None (오차 보정용 과거 예보는 온전한 자료로만)."""
    hours = pd.date_range(b - pd.Timedelta(days=DAYS_IN - 1) + pd.Timedelta(hours=1),
                          b + pd.Timedelta(days=1), freq="h")
    have = hourly.index.intersection(hours)
    if strict and len(have) < len(hours):
        return None, 0
    if len(have) < len(hours) * 0.8:
        return None, len(hours) - len(have)
    w = hourly.reindex(hourly.index.union(hours)).sort_index().ffill().loc[hours].copy()
    w["hour"] = w.index.hour
    w["dow"] = w.index.dayofweek
    return ((w[FEATURES].values.astype(np.float32) - mu) / sd), len(hours) - len(have)


def run(x, f=None):
    with torch.no_grad():
        if USE_WX:
            p = model(torch.tensor(x[None]), torch.tensor(f.reshape(1, -1)))
        else:
            p = model(torch.tensor(x[None]))
    return p.numpy()[0] * sd[0] + mu[0]


def norm_wx(rows):
    return np.nan_to_num((rows - w_mu) / w_sd).astype(np.float32)


# ---------------------------------------------------------------
# CAMS 2단계
# ---------------------------------------------------------------
obs_day = df.groupby("day")["pm25"].mean()           # 그날 평균 (채운 값 포함, 학습 때와 같음)
STACK, CAMS_D = None, None
if args.cams and Path(args.stack).exists():
    STACK = json.load(open(args.stack, encoding="utf-8"))
    c = pd.read_csv(args.cams, encoding="utf-8-sig")
    c["day"] = pd.to_datetime(c["time"]).dt.normalize()
    cnt = c.dropna(subset=["pm2_5"]).groupby(["point", "day"]).size().unstack(0)
    CAMS_D = c.groupby(["point", "day"])[["pm2_5", "dust", "aerosol_optical_depth"]].mean().unstack(0)
    CAMS_D.columns = [f"cams_{v}_{p_}" for v, p_ in CAMS_D.columns]
    CAMS_D[(cnt.reindex(CAMS_D.index).fillna(0) < 18).any(axis=1).values] = np.nan   # 하루 18시간 미만이면 비움


def stack(b, p, allow=None):
    """LSTM 예보 p(7개)에 CAMS를 더한 최종값과, 며칠 뒤별 CAMS 사용 여부.
    allow: 며칠 뒤별로 CAMS를 써도 되는지 (오차 보정용 과거 예보를 오늘 예보와 같은 조건으로 맞출 때)"""
    if STACK is None:
        return p, [False] * LEAD
    out, used = p.copy(), []
    for k in range(LEAD):
        cf = STACK["leads"].get(str(k + 1))
        t = b + pd.Timedelta(days=k + 1)
        row = {"base_pred": p[k], "obs_base": obs_day.get(b, np.nan),
               "cams_base": CAMS_D["cams_pm2_5_iksan"].get(b, np.nan)}
        for col in STACK["cams_cols"]:
            row[col] = CAMS_D[col].get(t, np.nan)
        x = np.array([row[cn] for cn in STACK["x_cols"]], dtype=float)
        if cf is None or np.isnan(x).any() or (allow is not None and not allow[k]):
            used.append(False)
            continue
        z = (x - np.array(cf["mean"])) / np.array(cf["scale"])
        out[k] = cf["intercept"] + float(np.dot(cf["coef"], z))
        used.append(True)
    return np.clip(out, 0, None), used


# ---------------------------------------------------------------
# 오늘 예보
# ---------------------------------------------------------------
x, added = input_window(base)
if x is None:
    raise SystemExit(f"기준일 {base.date()} 앞 7일 자료가 너무 적습니다. 자료를 다시 받아 주세요.")
if added:
    print(f"아직 없는 {added}시간은 직전 값으로 채웠습니다")

tgt = pd.date_range(base + pd.Timedelta(days=1), periods=LEAD, freq="D")
f = None
if USE_WX:
    if not args.weather:
        raise SystemExit("날씨 모델입니다. --weather 로 앞으로 7일 날씨 예보 csv를 주세요.")
    wd = daily_weather(pd.read_csv(args.weather, encoding="utf-8-sig"))
    fr = wd.reindex(tgt)
    if fr.isna().any().any():
        print(f"  ! 날씨 예보가 없는 날 {[d.date() for d in tgt[fr.isna().any(axis=1).values]]}: 학습 평균으로 대신")
    f = norm_wx(fr.values)
    print("날씨 예보 (하루 평균 풍속 m/s / 강수 mm): "
          + ", ".join(f"{d.month}/{d.day} {wd.at[d, 'wind']:.1f}/{wd.at[d, 'rain']:.0f}" for d in tgt if d in wd.index))
lstm_raw = run(x, f)
raw, cams_used = stack(base, lstm_raw)
if STACK is not None:
    print("CAMS 2단계 적용: " + " ".join(f"{k + 1}일{'O' if u else 'X'}" for k, u in enumerate(cams_used)))

# ---------------------------------------------------------------
# 최근 오차 보정
# ---------------------------------------------------------------
bias = np.zeros(LEAD)
bias_n = [0] * LEAD
if args.prevruns and USE_WX:
    P = prevruns_daily(pd.read_csv(args.prevruns, encoding="utf-8-sig"))
    issue = base + pd.Timedelta(days=1)
    errs = [[] for _ in range(LEAD)]
    for pb in pd.date_range(issue - pd.Timedelta(days=BIAS_DAYS + LEAD + 1), base - pd.Timedelta(days=1), freq="D"):
        xp, _ = input_window(pb, strict=True)
        if xp is None:
            continue
        ts = pd.date_range(pb + pd.Timedelta(days=1), periods=LEAD, freq="D")
        fp = np.stack([P[k + 1].reindex([t]).values[0] for k, t in enumerate(ts)])
        if np.isnan(fp).any():
            continue
        pp, _ = stack(pb, run(xp, norm_wx(fp)), allow=cams_used)   # 오늘 CAMS를 못 쓴 날은 과거도 빼고
        for k, t in enumerate(ts):
            if issue - pd.Timedelta(days=BIAS_DAYS) <= t < issue and day_cnt.get(t, 0) >= 18:
                errs[k].append(pp[k] - day_mean[t])
    for k in range(LEAD):
        bias_n[k] = len(errs[k])
        if len(errs[k]) >= BIAS_MIN:
            bias[k] = float(np.mean(errs[k]))
    print("최근 오차 보정 (지난 %d일, 예측-실제 평균): " % BIAS_DAYS
          + " ".join(f"{k + 1}일 {b:+.1f}({n})" for k, (b, n) in enumerate(zip(bias, bias_n))))
elif args.prevruns:
    print("  ! 날씨 모델이 아니라 최근 오차 보정을 건너뜁니다")

pred = np.clip(raw - bias, 0, None)

recent_real = real[df["day"].isin(pd.date_range(base - pd.Timedelta(days=DAYS_IN - 1), base))]
print(f"입력: {(base - pd.Timedelta(days=DAYS_IN - 1)).date()} ~ {base.date()}  (그 7일 실제 평균 {recent_real.mean():.1f} ㎍/㎥)")

daily = []
for k, d in enumerate(tgt):
    item = {"date": d.strftime("%Y-%m-%d"), "pm25": round(float(pred[k]), 1)}
    if d in day_cnt.index and day_cnt[d] >= 18:
        item["actual"] = round(float(day_mean[d]), 1)
    daily.append(item)
    print(f"  {item['date']}  예보 {item['pm25']:5.1f}  (LSTM {lstm_raw[k]:5.1f}, CAMS 2단계 {raw[k]:5.1f})"
          + (f"   실제 {item['actual']:5.1f}" if "actual" in item else ""))

# ---------------------------------------------------------------
# 정확도 표
# ---------------------------------------------------------------
accuracy = None
if Path(args.metrics).exists():
    m = json.load(open(args.metrics, encoding="utf-8"))
    sim = Path("results/week_bias_sim.json")
    page = Path("results/page_accuracy.json")
    if STACK is not None and page.exists():
        s_ = json.load(open(page, encoding="utf-8"))
        accuracy = {
            "test_period": s_["period"], "test_samples": s_["base_days"],
            "rows": [{"name": k, "mae": v, "me": i == 0} for i, (k, v) in enumerate(s_["rows"].items())],
            "note": s_["note"],
            "data_period": f'{m["train_period"].split(" ~ ")[0]} ~ {m["test_period"].split(" ~ ")[1]}',
        }
    elif "rows_2024" in m and sim.exists():
        s = json.load(open(sim, encoding="utf-8"))
        accuracy = {
            "test_period": s["period"], "test_samples": s["base_days"],
            "rows": [{"name": k, "mae": v, "me": i == 0} for i, (k, v) in enumerate(s["rows"].items())],
            "note": "그때 실제로 나왔던 날씨 예보를 넣어 잰 오차",
            "data_period": f'{m["train_period"].split(" ~ ")[0]} ~ {m["test_period"].split(" ~ ")[1]}',
        }
    elif "lead_mae" in m:
        accuracy = {
            "test_period": m["test_period"], "test_samples": m["samples"]["test"],
            "rows": [{"name": k, "mae": v, "me": k == "LSTM"} for k, v in m["lead_mae"].items()],
            "data_period": f'{m["train_period"].split(" ~ ")[0]} ~ {m["test_period"].split(" ~ ")[1]}',
        }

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
    "bias_correction": [round(float(b), 2) for b in bias],
    "cams_used": cams_used,
    "accuracy": accuracy,
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", encoding="utf-8") as fo:
    json.dump(out, fo, ensure_ascii=False, indent=2)
print(f"저장: {args.out}")
