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

BIAS_DAYS = 28        # 최근 오차를 볼 기간 (2단계 계수 파일에 정해져 있으면 그 값을 쓴다)
BIAS_STRENGTH = 1.0   # 평균 오차의 몇 배를 뺄지
BIAS_MIN = 5          # 며칠 뒤별로 이만큼은 있어야 보정

ap = argparse.ArgumentParser()
ap.add_argument("csv", help="시간별 csv (pm25, pm10, o3, no2, pm25_missing, 주변 측정소 열)")
ap.add_argument("--base", default=None,
                help="기준일 YYYY-MM-DD (기본: 한국 시각으로 어제 → 예보는 오늘부터 7일)")
ap.add_argument("--today", default=None, help="시험용: 오늘 날짜를 이 값으로 본다")
ap.add_argument("--model", default="results/week_model_wxn.pt,results/week_model_wxn_s1.pt,"
                                   "results/week_model_wxn_s2.pt,results/week_model_wxn_s3.pt",
                help="쉼표로 여러 개를 주면 예보를 평균한다 (씨드만 다른 LSTM 4개)")
ap.add_argument("--metrics", default="results/week_metrics_wxn.json")
ap.add_argument("--weather", default=None, help="앞으로 7일 날씨 시간별 csv. 날씨 모델일 때 필요")
ap.add_argument("--prevruns", default=None, help="지난 날씨 예보(previous runs) csv. 주면 최근 오차 보정")
ap.add_argument("--cams", default=None, help="CAMS 대기질 예보 시간별 csv (지점 iksan, yellowsea)")
ap.add_argument("--stack", default="results/stack_cams_coef.json")
ap.add_argument("--station", default="모현동")
ap.add_argument("--out", default="docs/forecast.json")
ap.add_argument("--target", default="pm25", choices=["pm25", "pm10"],
                help="pm10 이면 미세먼지 모델·계수(_pm10)를 쓰고 결과를 --out 에 따로 저장")
args = ap.parse_args()
TG = args.target
if TG == "pm10":   # 미세먼지는 같은 구조의 모델·계수 파일 이름에 _pm10 이 붙는다
    if args.model == ap.get_default("model"):
        args.model = ",".join(["results/week_model_wxn_pm10.pt"] + [f"results/week_model_wxn_pm10_s{i}.pt" for i in range(1, 8)])
    if args.metrics == ap.get_default("metrics"):
        args.metrics = "results/week_metrics_wxn_pm10.json"
    if args.stack == ap.get_default("stack"):
        args.stack = "results/stack_cams_coef_pm10.json"

MODEL_FILES = [m for m in args.model.split(",") if Path(m).exists()]
if args.cams and Path(args.stack).exists():
    # 2단계 계수는 특정 LSTM 묶음으로 학습했으므로 같은 묶음을 쓴다
    listed = json.load(open(args.stack, encoding="utf-8")).get("models")
    if listed and all(Path(m).exists() for m in listed):
        MODEL_FILES = listed
if not MODEL_FILES:
    raise SystemExit(f"모델 파일이 없습니다: {args.model}")
ck = torch.load(MODEL_FILES[0], map_location="cpu")
FEATURES, LEAD, DAYS_IN = ck["features"], ck["lead"], ck["days_in"]
mu, sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)
TI = FEATURES.index(TG)          # 출력(대상)의 정규화 기준 위치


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
MODELS = []
for mf in MODEL_FILES:
    c_ = torch.load(mf, map_location="cpu")
    m_ = (WeekLSTMWx(len(FEATURES), c_["hidden"], LEAD * len(w_mu), LEAD) if USE_WX
          else WeekLSTM(len(FEATURES), c_["hidden"], LEAD))
    m_.load_state_dict({k: v for k, v in c_["state"].items() if not k.startswith("cls.")})
    m_.eval()
    MODELS.append(m_)
print(f"LSTM {len(MODELS)}개 평균")

# ---------------------------------------------------------------
# 자료
# ---------------------------------------------------------------
df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"])
hourly = df.set_index("time").sort_index()
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
MISS = f"{TG}_missing" if f"{TG}_missing" in df else "pm25_missing"
real = df[TG].where(df[MISS] == 0)
day_mean = real.groupby(df["day"]).mean()
day_cnt = (df[MISS] == 0).groupby(df["day"]).sum()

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
            ps = [m_(torch.tensor(x[None]), torch.tensor(f.reshape(1, -1))).numpy()[0] for m_ in MODELS]
        else:
            ps = [m_(torch.tensor(x[None])).numpy()[0] for m_ in MODELS]
    return np.mean(ps, axis=0) * sd[TI] + mu[TI]


def norm_wx(rows):
    return np.nan_to_num((rows - w_mu) / w_sd).astype(np.float32)


# ---------------------------------------------------------------
# CAMS 2단계 (계산은 stack_apply.py)
# ---------------------------------------------------------------
STK = None
if args.cams and Path(args.stack).exists() and USE_WX:
    from stack_apply import Stacker, obs_features
    STK = Stacker(args.stack, args.cams, base)
    BIAS_DAYS, BIAS_STRENGTH = STK.bias_days, STK.bias_strength
    print(f"2단계 계수 {STK.name} (CAMS {STK.max_lead}일 뒤까지), 최근 오차 보정 {BIAS_DAYS}일 × {BIAS_STRENGTH:g}")


def stack(b, p, wx_raw, allow=None):
    if STK is None:
        return p, [False] * LEAD
    return STK.predict(b, p, wx_raw, obs_features(hourly, b, TG), allow)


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
    wx_today = fr.values
    print("날씨 예보 (하루 평균 풍속 m/s / 강수 mm): "
          + ", ".join(f"{d.month}/{d.day} {wd.at[d, 'wind']:.1f}/{wd.at[d, 'rain']:.0f}" for d in tgt if d in wd.index))
lstm_raw = run(x, f)
raw, cams_used = stack(base, lstm_raw, wx_today if USE_WX else None)
if STK is not None:
    print("2단계 적용: " + " ".join(f"{k + 1}일{'O' if u else 'X'}" for k, u in enumerate(cams_used)))

# ---------------------------------------------------------------
# 최근 오차 보정
# ---------------------------------------------------------------
bias = np.zeros(LEAD)
bias_n = [0] * LEAD
if args.prevruns and USE_WX and BIAS_DAYS > 0:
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
        pp, _ = stack(pb, run(xp, norm_wx(fp)), fp, allow=cams_used)   # 오늘 2단계를 못 쓴 날은 과거도 빼고
        for k, t in enumerate(ts):
            if issue - pd.Timedelta(days=BIAS_DAYS) <= t < issue and day_cnt.get(t, 0) >= 18:
                errs[k].append(pp[k] - day_mean[t])
    for k in range(LEAD):
        bias_n[k] = len(errs[k])
        if len(errs[k]) >= BIAS_MIN:
            bias[k] = BIAS_STRENGTH * float(np.mean(errs[k]))
    print("최근 오차 보정 (지난 %d일, 예측-실제 평균): " % BIAS_DAYS
          + " ".join(f"{k + 1}일 {b:+.1f}({n})" for k, (b, n) in enumerate(zip(bias, bias_n))))
elif args.prevruns:
    print("  ! 날씨 모델이 아니라 최근 오차 보정을 건너뜁니다")

pred = np.clip(raw - bias, 0, None)

# ---------------------------------------------------------------
# 오늘 예보를 오늘 측정값으로 고치기
#   이미 측정된 시간은 실제값, 남은 시간은 (α × 예보 + (1-α) × 최근 3시간 평균)으로 채워 하루 평균을 낸다.
#   α는 시각별로 최근 3개월에서 고른 값 (nowcast_sim.py). 2024년 확인: 12시 3.27→2.37, 18시 →1.25 ㎍/㎥
# ---------------------------------------------------------------
NOW_ALPHA = {0: 1.0, 3: 1.0, 6: 1.0, 9: 0.75, 12: 0.5, 15: 0.5, 18: 0.5, 21: 0.25}
today_hours = 0
if not args.base:
    t0 = base + pd.Timedelta(days=1)
    g = df[(df["time"] > t0) & (df["time"] <= t0 + pd.Timedelta(days=1)) & (df[MISS] == 0)]
    if len(g):
        last_hr = int((g["time"].max() - t0).total_seconds() // 3600)
        known = g[TG]
        last3 = g[g["time"] > g["time"].max() - pd.Timedelta(hours=3)][TG].mean()
        a = NOW_ALPHA[max(h for h in NOW_ALPHA if h <= last_hr)]
        rest = a * pred[0] + (1 - a) * last3
        before = pred[0]
        pred[0] = (known.sum() + max(24 - len(known), 0) * rest) / 24
        today_hours = last_hr
        print(f"오늘 {last_hr}시까지 측정 {len(known)}시간 반영 (α={a}): {before:.1f} → {pred[0]:.1f}")

recent_real = real[df["day"].isin(pd.date_range(base - pd.Timedelta(days=DAYS_IN - 1), base))]
print(f"입력: {(base - pd.Timedelta(days=DAYS_IN - 1)).date()} ~ {base.date()}  (그 7일 실제 평균 {recent_real.mean():.1f} ㎍/㎥)")

daily = []
for k, d in enumerate(tgt):
    item = {"date": d.strftime("%Y-%m-%d"), TG: round(float(pred[k]), 1)}
    if d in day_cnt.index and day_cnt[d] >= 18:
        item["actual"] = round(float(day_mean[d]), 1)
    daily.append(item)
    print(f"  {item['date']}  예보 {item[TG]:5.1f}  (LSTM {lstm_raw[k]:5.1f}, 2단계 {raw[k]:5.1f})"
          + (f"   실제 {item['actual']:5.1f}" if "actual" in item else ""))

# ---------------------------------------------------------------
# 정확도 표
# ---------------------------------------------------------------
accuracy = None
if Path(args.metrics).exists():
    m = json.load(open(args.metrics, encoding="utf-8"))
    sim = Path("results/week_bias_sim.json")
    page = Path("results/page_accuracy.json" if TG == "pm25" else "results/page_accuracy_pm10.json")
    if STK is not None and page.exists():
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
    "target": TG,
    "current": current,
    "station": args.station,
    "base_date": base.strftime("%Y-%m-%d"),
    "generated_at": pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M"),
    "daily": daily,
    "bias_correction": [round(float(b), 2) for b in bias],
    "cams_used": cams_used,
    "today_observed_hours": today_hours,
    "accuracy": accuracy,
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", encoding="utf-8") as fo:
    json.dump(out, fo, ensure_ascii=False, indent=2)
print(f"저장: {args.out}")

