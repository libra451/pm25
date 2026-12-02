# train_week_wx.py
# 주간 예보 + 날씨: 지난 7일 측정값(모현동 + 주변 5곳)에 더해 "앞으로 7일의 날씨"를 넣는다.
#
#   python train_week_wx.py
#   python train_week_wx.py --seed 2
#
# 필요한 파일
#   data/processed/모현동_near_clean.csv   (build_near.py)
#   data/raw/weather_archive.csv           (fetch_weather.py) 과거 실제 날씨 → 학습
#   data/raw/weather_prevruns.csv          (fetch_weather.py) 그때 나왔던 예보 → 현실 성능 검증
#
# 학습은 실제 날씨로 한다 (2017~2023년의 '그때 예보'는 구할 수 없음).
# 그래서 평가는 두 가지로 한다.
#   A. 실제 날씨를 넣었을 때 = 예보가 완벽했다고 가정한 상한
#   B. 2024년 이후, 그때 실제로 나왔던 예보를 넣었을 때 = 현실 성능
#      k일 뒤를 맞힐 때 'k일 전에 나온 예보'를 쓴다. 실제 운용(그날 0시 반 예보)보다
#      하루 가까이 더 오래된 예보라 조금 불리하게 잰 값이다.
# 분할, 샘플 규칙, 정규화는 train_week.py 와 같다 (같은 테스트 기준일에서 비교 가능).

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from weather_feat import DAY_FEATS, daily_weather, prevruns_daily

DAYS_IN, LEAD = 7, 7
EPOCHS, BATCH, HIDDEN, LR = 150, 16, 32, 1e-3
MIN_HOURS, MAX_FILLED = 18, 0.3
BASE_FEATS = ["pm25", "pm10", "o3", "no2", "hour", "dow"]

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="data/processed/모현동_near_clean.csv")
ap.add_argument("--start", default="2017-01-01")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--target", default="pm25", choices=["pm25", "pm10"], help="맞힐 대상: pm25(초미세먼지) 또는 pm10(미세먼지)")
ap.add_argument("--bad-weight", type=float, default=0.0,
                help="나쁨(35 초과) 날의 오차에 곱할 추가 가중치 (예: 3 → 나쁨 날은 4배로 센다)")
ap.add_argument("--cls", action="store_true", help="나쁨일 확률을 내는 분류 출력을 함께 학습")
ap.add_argument("--noise", action="store_true",
                help="학습 때 날씨에 실제 예보 오차(2025-01~2026-11, 테스트 기간 밖)를 섞는다")
args = ap.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------
# 1) 측정 자료 (train_week.py 와 같은 방식)
# ---------------------------------------------------------------
df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"])
FEATURES = BASE_FEATS + [c for c in df.columns if c.startswith("pm25_") and c != "pm25_missing"]
df = df[df["time"] > pd.Timestamp(args.start)].reset_index(drop=True)
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
counts = df.groupby("day").size()
full_days = counts[counts == 24].index
df = df[df["day"].isin(full_days)].reset_index(drop=True)
days = list(full_days)
nd = len(days)
hourly = df[FEATURES].values.astype(np.float32).reshape(nd, 24, len(FEATURES))
TGT = FEATURES.index(args.target)
if args.target == "pm25":
    miss = df["pm25_missing"]
else:
    # PM10은 원본(확정자료)에서 비어 있던 시각을 따로 표시한 파일을 쓴다 (prepare 단계에서 채운 값은 평가에서 뺀다)
    m10 = pd.read_csv("data/processed/모현동_pm10_missing.csv", encoding="utf-8-sig", parse_dates=["time"])
    miss = df["time"].map(m10.set_index("time")["pm10_missing"]).fillna(1).astype(int)
real = df[args.target].where(miss == 0)
day_mean = real.groupby(df["day"]).mean().values.astype(np.float32)
day_real = (miss == 0).groupby(df["day"]).sum().values
day_ok = day_real >= MIN_HOURS
day_filled = 1 - day_real / 24

d_train, d_val = int(nd * 0.70), int(nd * 0.85)
print(f"[1] {nd}일. 학습 ~{days[d_train-1].date()} / 검증 ~{days[d_val-1].date()} / 테스트 {days[d_val].date()}~")

mu = hourly[:d_train].reshape(-1, len(FEATURES)).mean(axis=0)
sd = hourly[:d_train].reshape(-1, len(FEATURES)).std(axis=0)
sd[sd == 0] = 1.0
scaled = (hourly - mu) / sd
y_mu, y_sd = float(mu[TGT]), float(sd[TGT])

# ---------------------------------------------------------------
# 2) 날씨: 하루 단위로 묶고, 학습 구간 기준으로 정규화
# ---------------------------------------------------------------
arch = daily_weather(pd.read_csv("data/raw/weather_archive.csv", encoding="utf-8-sig"))
arch = arch.reindex(pd.DatetimeIndex(days))
w_mu = arch.iloc[:d_train].mean().values.astype(np.float32)
w_sd = arch.iloc[:d_train].std().values.astype(np.float32)
w_sd[w_sd == 0] = 1.0
W = ((arch.values - w_mu) / w_sd).astype(np.float32)          # [일, 8]
print(f"[2] 날씨 하루 특징 {len(DAY_FEATS)}개: {', '.join(DAY_FEATS)}  (빈 날 {np.isnan(W).any(axis=1).sum()}일)")

prev_path = Path("data/raw/weather_prevruns.csv")
P = None
if prev_path.exists():
    pr = prevruns_daily(pd.read_csv(prev_path, encoding="utf-8-sig"))
    P = {k: ((v.reindex(pd.DatetimeIndex(days)).values - w_mu) / w_sd).astype(np.float32) for k, v in pr.items()}


# 예보 오차 모음: k일 전 예보 - 실제 날씨 (정규화 단위). 테스트 기간(~2024)과 겹치지 않는 기간만 쓴다.
ERR = None
if args.noise:
    if P is None:
        raise SystemExit("--noise 에는 data/raw/weather_prevruns.csv 가 필요합니다")
    arch_all = daily_weather(pd.read_csv("data/raw/weather_archive.csv", encoding="utf-8-sig"))
    win = arch_all.index[(arch_all.index >= "2025-01-01") & (arch_all.index <= arch_all.index.max())]
    ERR = {}
    for k, v in pr.items():
        e = ((v.reindex(win) - arch_all.reindex(win)) / w_sd).dropna().values.astype(np.float32)
        ERR[k] = e
    print(f"    예보 오차 모음: {win.min().date()} ~ {win.max().date()}, "
          + ", ".join(f"{k}일전 {len(e)}일" for k, e in ERR.items()))


def add_err(F, rng):
    """F: [n, 7*8]. 각 샘플의 k일 뒤 날씨에 'k일 전 예보 오차'를 하나씩 골라 더한다."""
    F = F.reshape(len(F), LEAD, -1).copy()
    for k in range(LEAD):
        pool = ERR[k + 1]
        F[:, k, :] += pool[rng.integers(0, len(pool), len(F))]
    return F.reshape(len(F), -1)


# ---------------------------------------------------------------
# 3) 샘플
# ---------------------------------------------------------------
def make(lo, hi):
    X, F, Y, M, B = [], [], [], [], []
    for b in range(DAYS_IN - 1, nd - LEAD):
        t0, t1 = b + 1, b + LEAD
        if t0 < lo or t1 >= hi:
            continue
        if day_filled[b - DAYS_IN + 1:b + 1].mean() > MAX_FILLED:
            continue
        if days[t1] - days[b - DAYS_IN + 1] != pd.Timedelta(days=DAYS_IN + LEAD - 1):
            continue
        f = W[t0:t1 + 1]
        if np.isnan(f).any():
            continue
        X.append(scaled[b - DAYS_IN + 1:b + 1].reshape(-1, len(FEATURES)))
        F.append(f.reshape(-1))
        Y.append((day_mean[t0:t1 + 1] - y_mu) / y_sd)
        M.append(day_ok[t0:t1 + 1])
        B.append(b)
    return (np.array(X, np.float32), np.array(F, np.float32),
            np.nan_to_num(np.array(Y, np.float32)), np.array(M, bool), np.array(B))


Xtr, Ftr, Ytr, Mtr, Btr = make(0, d_train)
Xva, Fva, Yva, Mva, Bva = make(d_train, d_val)
Xte, Fte, Yte, Mte, Bte = make(d_val, nd)
print(f"[3] 샘플 수 - 학습 {len(Xtr)} / 검증 {len(Xva)} / 테스트 {len(Xte)}")


# ---------------------------------------------------------------
# 4) 모델: LSTM으로 지난 7일을 요약하고, 앞으로 7일 날씨를 이어 붙여 7일을 낸다
# ---------------------------------------------------------------
BAD = 35.5 if args.target == "pm25" else 80.5   # 나쁨 기준 (㎍/㎥): PM2.5 36 이상, PM10 81 이상


class WeekLSTMWx(nn.Module):
    def __init__(self, n_feat, hidden, n_wx, lead, cls=False):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Sequential(nn.Linear(hidden + n_wx, 64), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, lead))
        self.cls = (nn.Sequential(nn.Linear(hidden + n_wx, 64), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(64, lead)) if cls else None)

    def forward(self, x, f, with_cls=False):
        out, _ = self.lstm(x)
        h = torch.cat([self.drop(out[:, -1, :]), f], dim=1)
        if with_cls:
            return self.head(h), self.cls(h)
        return self.head(h)


BAD_Z = None          # 정규화 단위의 나쁨 기준 (아래에서 채움)


def masked_mse(p, y, m):
    m = m.float()
    w = m
    if args.bad_weight:
        w = m * (1 + args.bad_weight * (y > BAD_Z).float())
    return (((p - y) ** 2) * w).sum() / w.sum().clamp(min=1)


T = lambda a: torch.tensor(a).to(device)
BAD_Z = (BAD - y_mu) / y_sd
model = WeekLSTMWx(len(FEATURES), HIDDEN, Ftr.shape[1], LEAD, cls=args.cls).to(device)
bad_tr = ((Ytr > BAD_Z) & Mtr).sum() / Mtr.sum()
pos_weight = torch.tensor((1 - bad_tr) / max(bad_tr, 1e-3), device=device)
bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
print(f"    학습 구간 나쁨 비율 {bad_tr * 100:.1f}%  (가중치 {args.bad_weight}, 분류 {'켬' if args.cls else '끔'})")


def loss_fn(xb, fb, yb, mb):
    if not args.cls:
        return masked_mse(model(xb, fb), yb, mb)
    reg, logit = model(xb, fb, with_cls=True)
    mf = mb.float()
    c = (bce(logit, (yb > BAD_Z).float()) * mf).sum() / mf.sum().clamp(min=1)
    return masked_mse(reg, yb, mb) + 0.5 * c
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
Xtr_t, Ftr_t, Ytr_t, Mtr_t = T(Xtr), T(Ftr), T(Ytr), T(Mtr)
Xva_t, Fva_t, Yva_t, Mva_t = T(Xva), T(Fva), T(Yva), T(Mva)
rng = np.random.default_rng(args.seed)
if ERR is not None:
    Fva_t = T(add_err(Fva, np.random.default_rng(0)))    # 검증도 '예보 같은' 날씨로 (고정)

print(f"\n[4] 학습 (에폭 {EPOCHS})")
best, best_state = float("inf"), None
for ep in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xtr_t), device=device)
    Fep = T(add_err(Ftr, rng)) if ERR is not None else Ftr_t   # 에폭마다 오차를 새로 뽑는다
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        opt.zero_grad()
        loss_fn(Xtr_t[b], Fep[b], Ytr_t[b], Mtr_t[b]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        v = ((model(Xva_t, Fva_t) - Yva_t).abs() * Mva_t).sum().item() / Mva_t.sum().item() * y_sd
    if v < best:
        best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    if ep == 1 or ep % 25 == 0:
        print(f"    epoch {ep:3d}  val MAE {v:.2f}")
model.load_state_dict(best_state)
model.eval()
print(f"    검증 MAE가 가장 낮았던 모델 사용 (val MAE {best:.2f})")


# ---------------------------------------------------------------
# 5) 평가
# ---------------------------------------------------------------
def predict(X, F):
    with torch.no_grad():
        return model(T(X), T(F)).cpu().numpy() * y_sd + y_mu


def predict_prob(X, F):
    with torch.no_grad():
        return torch.sigmoid(model(T(X), T(F), with_cls=True)[1]).cpu().numpy()


def bad_scores(flag, truth, mask):
    """나쁨 맞힘(적중률), 헛경보(나쁨이라 했는데 아님), CSI(둘 다 반영한 점수)"""
    f, t = flag[mask], truth[mask]
    hit, miss, fa = (f & t).sum(), (~f & t).sum(), (f & ~t).sum()
    return {"hit_rate": float(hit / max(hit + miss, 1)), "false_alarm": float(fa / max(hit + fa, 1)),
            "csi": float(hit / max(hit + miss + fa, 1)), "n_bad": int(t.sum()), "n_flag": int(f.sum())}


# 분류 기준: 검증 구간(예보 같은 날씨)에서 CSI가 가장 높은 확률 기준
THR = None
if args.cls:
    Fva_eval = add_err(Fva, np.random.default_rng(0)) if ERR is not None else Fva
    pv = predict_prob(Xva, Fva_eval)
    tv = np.stack([day_mean[b + 1:b + LEAD + 1] for b in Bva]) > BAD
    best_c = -1
    for th in np.arange(0.1, 0.95, 0.05):
        c = bad_scores(pv > th, tv, Mva)["csi"]
        if c > best_c:
            best_c, THR = c, float(th)
    print(f"    검증 구간에서 고른 나쁨 확률 기준 {THR:.2f} (검증 CSI {best_c:.2f}, 나쁨 {int((tv & Mva).sum())}건)")


true = np.stack([day_mean[b + 1:b + LEAD + 1] for b in Bte])
pred_A = predict(Xte, Fte)


def lead_mae(p, rows=None):
    rows = np.ones(len(p), bool) if rows is None else rows
    return [float(np.abs(p[rows, k] - true[rows, k])[Mte[rows, k]].mean()) for k in range(LEAD)]


# 주변 측정소 모델(날씨 없음)의 같은 기준일 예측
base_days = [days[b] for b in Bte]
if args.target == "pm25":
    near = pd.read_csv("results/week_test_predictions_near.csv", parse_dates=["base_day"])
    near_map = {(r.base_day, r.lead): r.lstm for r in near.itertuples()}
    pred_N = np.array([[near_map.get((d, k + 1), np.nan) for k in range(LEAD)] for d in base_days])
    has_N = ~np.isnan(pred_N).any(axis=1)
else:                      # PM10은 날씨 없는 비교 모델이 없다
    pred_N = np.full((len(Bte), LEAD), np.nan)
    has_N = np.ones(len(Bte), bool)
base_C = np.repeat(np.array([hourly[b - 6:b + 1, :, TGT].mean() for b in Bte])[:, None], LEAD, axis=1)

res = {"rows_all": {}, "rows_2024": {}}
print(f"\n[5-A] 테스트 전체 ({has_N.sum()}개 기준일, {days[d_val].date()}~) MAE")
for name, p in [("주변 측정소 모델(날씨 없음)", pred_N), ("+ 날씨: 실제 날씨(완벽한 예보 가정)", pred_A),
                ("최근 7일 평균 유지", base_C)]:
    if np.isnan(p).all():
        continue
    v = lead_mae(p, has_N)
    res["rows_all"][name] = [round(x, 2) for x in v]
    print(f"    {name:30s}" + "".join(f"{x:5.1f}" for x in v) + f"  평균 {np.mean(v):.2f}")

pred_B = None
if P is not None:
    ok = []
    FB = []
    for b in Bte:
        f = np.stack([P[k + 1][b + k + 1] for k in range(LEAD)])     # k+1일 뒤 ← (k+1)일 전 예보
        ok.append(not np.isnan(f).any())
        FB.append(np.nan_to_num(f).reshape(-1))
    ok = np.array(ok) & has_N
    pred_B = predict(Xte, np.array(FB, np.float32))
    first = min(days[b] for b, o in zip(Bte, ok) if o) if ok.any() else None
    print(f"\n[5-B] 그때 나온 예보가 있는 기준일 ({ok.sum()}개, {first.date() if first is not None else '-'}~) MAE")
    for name, p in [("주변 측정소 모델(날씨 없음)", pred_N), ("+ 날씨: 그때 나온 예보 (현실)", pred_B),
                    ("+ 날씨: 실제 날씨 (상한)", pred_A), ("최근 7일 평균 유지", base_C)]:
        if np.isnan(p).all():
            continue
        v = lead_mae(p, ok)
        res["rows_2024"][name] = [round(x, 2) for x in v]
        print(f"    {name:30s}" + "".join(f"{x:5.1f}" for x in v) + f"  평균 {np.mean(v):.2f}")
    res["n_2024"] = int(ok.sum())
    tb = true > BAD
    sc_reg = bad_scores(pred_B > BAD, tb, Mte & ok[:, None])
    sc_near = bad_scores(np.nan_to_num(pred_N) > BAD, tb, Mte & ok[:, None])
    print(f"    나쁨 날 (그때 나온 예보, 전체 {sc_reg['n_bad']}건): "
          f"값으로 판정 적중 {sc_reg['hit_rate'] * 100:.0f}% 헛경보 {sc_reg['false_alarm'] * 100:.0f}% CSI {sc_reg['csi']:.2f}"
          f" | 날씨없는 모델 적중 {sc_near['hit_rate'] * 100:.0f}% CSI {sc_near['csi']:.2f}")
    res["bad_reg"], res["bad_near"] = sc_reg, sc_near
    if args.cls:
        prob_B = predict_prob(Xte, np.array(FB, np.float32))
        sc_cls = bad_scores(prob_B > THR, tb, Mte & ok[:, None])
        print(f"    나쁨 날 확률 판정(기준 {THR:.2f}): 적중 {sc_cls['hit_rate'] * 100:.0f}% "
              f"헛경보 {sc_cls['false_alarm'] * 100:.0f}% CSI {sc_cls['csi']:.2f} (나쁨이라 한 날 {sc_cls['n_flag']}건)")
        res["bad_cls"], res["threshold"] = sc_cls, THR
        res["bad_cls_by_lead"] = [bad_scores(prob_B[:, k] > THR, tb[:, k], (Mte & ok[:, None])[:, k]) for k in range(LEAD)]
    spread = [float(pred_B[ok, k].std() / true[ok & Mte[:, k], k].std()) for k in range(LEAD)]
    print("    예보값 출렁임 ÷ 실제 출렁임 (현실): " + " ".join(f"{x:.2f}" for x in spread))
    res["spread_2024"] = [round(x, 2) for x in spread]

# ---------------------------------------------------------------
# 6) 저장
# ---------------------------------------------------------------
tag = (("n" if args.noise else "") + ("" if args.target == "pm25" else "_pm10") + (f"_bw{args.bad_weight:g}" if args.bad_weight else "")
       + ("_cls" if args.cls else "") + ("" if args.seed == 42 else f"_s{args.seed}"))
Path("results").mkdir(exist_ok=True)
torch.save({"state": best_state, "mu": mu.tolist(), "sd": sd.tolist(), "features": FEATURES,
            "hidden": HIDDEN, "lead": LEAD, "days_in": DAYS_IN, "weather": True, "target": args.target,
            "cls": args.cls, "threshold": THR,
            "w_mu": w_mu.tolist(), "w_sd": w_sd.tolist(), "w_feats": DAY_FEATS},
           f"results/week_model_wx{tag}.pt")
res.update({"seed": args.seed, "best_val_mae": round(best, 3), "samples": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
            "train_period": f"{days[0].date()} ~ {days[d_train-1].date()}",
            "test_period": f"{days[d_val].date()} ~ {days[-1].date()}"})
json.dump(res, open(f"results/week_metrics_wx{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
recs = []
for i, b in enumerate(Bte):
    for k in range(LEAD):
        recs.append({"base_day": days[b].date(), "lead": k + 1, "actual": round(float(true[i, k]), 1) if Mte[i, k] else None,
                     "near": pred_N[i, k], "wx_actual_weather": round(float(pred_A[i, k]), 1),
                     "wx_forecast_weather": round(float(pred_B[i, k]), 1) if pred_B is not None else None})
pd.DataFrame(recs).to_csv(f"results/week_test_predictions_wx{tag}.csv", index=False, encoding="utf-8-sig")
print(f"\n저장: results/week_model_wx{tag}.pt, week_metrics_wx{tag}.json, week_test_predictions_wx{tag}.csv")
