# train_week.py
# 익산 PM2.5 주간 예보: 오늘까지 7일을 보고 내일부터 7일간의 하루 평균을 맞힌다
#
#   python train_week.py data/processed/모현동_10y_clean.csv --start 2017-01-01 --tag 8y   (페이지에 쓰는 모델)
#   python train_week.py data/processed/모현동_clean.csv                                   (2024년 1년치만)
#   python train_week.py data/processed/모현동_near_clean.csv --start 2017-01-01 --tag near --near  (주변 측정소 추가)
#   python train_week.py data/processed/모현동_clean.csv --seed 2
#
# 입력: 기준일(오늘)까지 과거 7일 = 168시간 × 6변수 (pm25, pm10, o3, no2, hour, dow)
# 출력: 1~7일 뒤 하루 평균 PM2.5 7개를 한 번에 낸다
#
# 하루의 경계: 확정자료는 01시~24시가 하루다. 24시는 prepare.py에서 다음날 00시로
#             바뀌어 있으므로, 시각에서 1시간을 빼서 날짜를 정한다.
# 분할: 날짜 기준 시간순 70 / 15 / 15. 맞힐 7일이 전부 같은 구간 안에 있는 샘플만 쓴다.
# 정규화 기준은 학습 구간에서만 계산한다.
#
# 결과: results/week_metrics.json, results/week_model.pt,
#       results/week_test_predictions.csv, results/week_lead_mae.png

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt

DAYS_IN = 7          # 과거 며칠을 볼지
LEAD = 7             # 며칠 앞까지 맞힐지
EPOCHS = 150
BATCH = 16
HIDDEN = 32
LR = 1e-3
MIN_HOURS = 18       # 하루 중 실제 측정이 이 시간 미만이면 그날은 정답에서 뺀다
MAX_FILLED = 0.3     # 입력 7일 중 채워 넣은 값이 이 비율을 넘으면 그 샘플은 쓰지 않는다
FEATURES = ["pm25", "pm10", "o3", "no2", "hour", "dow"]

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--start", default=None, help="이 날짜부터만 쓴다 (예: 2017-01-01)")
ap.add_argument("--tag", default="", help="결과 파일 이름에 붙일 꼬리말 (예: 10y)")
ap.add_argument("--near", action="store_true", help="주변 측정소 PM2.5 열(pm25_*)도 입력에 넣는다")
args = ap.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------
# 1) 읽기, 날짜 붙이기
# ---------------------------------------------------------------
df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"])
if args.near:
    extra = [c for c in df.columns if c.startswith("pm25_") and c != "pm25_missing"]
    if not extra:
        raise SystemExit("--near 를 줬는데 주변 측정소 열이 없습니다. build_near.py 로 만든 csv를 쓰세요.")
    FEATURES = FEATURES + extra
    print(f"    주변 측정소 {len(extra)}곳 추가: {', '.join(extra)}")
if args.start:
    df = df[df["time"] > pd.Timestamp(args.start)].reset_index(drop=True)
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
counts = df.groupby("day").size()
full_days = counts[counts == 24].index          # 24시간이 다 있는 날만
df = df[df["day"].isin(full_days)].reset_index(drop=True)
days = list(full_days)
nd = len(days)
print(f"[1] {nd}일  {days[0].date()} ~ {days[-1].date()}   장치: {device}")

hourly = df[FEATURES].values.astype(np.float32).reshape(nd, 24, len(FEATURES))

# 하루 평균 (정답). 채워 넣은 값이 아닌 실제 측정만으로 계산한다.
real = df["pm25"].where(df["pm25_missing"] == 0)
day_mean = real.groupby(df["day"]).mean().values.astype(np.float32)
day_real = (df["pm25_missing"] == 0).groupby(df["day"]).sum().values
day_ok = day_real >= MIN_HOURS
day_filled = 1 - day_real / 24
print(f"    실제 측정이 {MIN_HOURS}시간 미만이라 정답에서 뺀 날: {(~day_ok).sum()}일")
# 입력용 하루 평균(채운 값 포함, 기준선 계산에 사용)
day_mean_in = hourly[:, :, 0].mean(axis=1)

# ---------------------------------------------------------------
# 2) 날짜 기준 시간순 분할
# ---------------------------------------------------------------
d_train = int(nd * 0.70)
d_val = int(nd * 0.85)
print(f"[2] 학습 {days[0].date()} ~ {days[d_train-1].date()}")
print(f"    검증 {days[d_train].date()} ~ {days[d_val-1].date()}")
print(f"    테스트 {days[d_val].date()} ~ {days[-1].date()}")

# ---------------------------------------------------------------
# 3) 정규화 - 학습 구간 시간자료로만
# ---------------------------------------------------------------
flat_train = hourly[:d_train].reshape(-1, len(FEATURES))
mu = flat_train.mean(axis=0)
sd = flat_train.std(axis=0)
sd[sd == 0] = 1.0
scaled = (hourly - mu) / sd
y_mu, y_sd = float(mu[0]), float(sd[0])
print(f"[3] 정규화 기준(학습 구간): PM2.5 평균 {y_mu:.2f}, 표준편차 {y_sd:.2f}")


# ---------------------------------------------------------------
# 4) 샘플: 기준일 b 까지 7일 → b+1 ~ b+7 하루 평균
# ---------------------------------------------------------------
def make(lo, hi):
    """맞힐 7일이 모두 [lo, hi) 안에 있는 기준일만 쓴다."""
    X, Y, M, B = [], [], [], []
    for b in range(DAYS_IN - 1, nd - LEAD):
        t0, t1 = b + 1, b + LEAD
        if t0 < lo or t1 >= hi:
            continue
        if day_filled[b - DAYS_IN + 1:b + 1].mean() > MAX_FILLED:
            skipped[0] += 1
            continue
        if days[t1] - days[b - DAYS_IN + 1] != pd.Timedelta(days=DAYS_IN + LEAD - 1):
            skipped[0] += 1          # 중간에 날짜가 빠진 구간
            continue
        X.append(scaled[b - DAYS_IN + 1:b + 1].reshape(-1, len(FEATURES)))
        Y.append((day_mean[t0:t1 + 1] - y_mu) / y_sd)
        M.append(day_ok[t0:t1 + 1])
        B.append(b)
    return (np.array(X, np.float32), np.nan_to_num(np.array(Y, np.float32)),
            np.array(M, bool), np.array(B))


skipped = [0]
Xtr, Ytr, Mtr, Btr = make(0, d_train)
Xva, Yva, Mva, Bva = make(d_train, d_val)
Xte, Yte, Mte, Bte = make(d_val, nd)
print(f"[4] 샘플 수 - 학습 {len(Xtr)} / 검증 {len(Xva)} / 테스트 {len(Xte)}")
print(f"    결측이 많거나 날짜가 끊겨서 뺀 기준일 {skipped[0]}개")
print(f"    입력 {Xtr.shape[1]}시간 × {Xtr.shape[2]}변수 → 출력 {LEAD}일")


# ---------------------------------------------------------------
# 5) 모델
# ---------------------------------------------------------------
class WeekLSTM(nn.Module):
    def __init__(self, n_feat, hidden, lead):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden, lead)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :]))


def masked_mse(p, y, m):
    m = m.float()
    return (((p - y) ** 2) * m).sum() / m.sum().clamp(min=1)


model = WeekLSTM(len(FEATURES), HIDDEN, LEAD).to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
T = lambda a: torch.tensor(a).to(device)
Xtr_t, Ytr_t, Mtr_t = T(Xtr), T(Ytr), T(Mtr)
Xva_t, Yva_t, Mva_t = T(Xva), T(Yva), T(Mva)

print(f"\n[5] 학습 시작 (에폭 {EPOCHS})")
best, best_state = float("inf"), None
for ep in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xtr_t), device=device)
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        opt.zero_grad()
        loss = masked_mse(model(Xtr_t[b]), Ytr_t[b], Mtr_t[b])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pv = model(Xva_t)
        val_mae = ((pv - Yva_t).abs() * Mva_t).sum().item() / Mva_t.sum().item() * y_sd
    if val_mae < best:
        best = val_mae
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if ep == 1 or ep % 25 == 0:
        print(f"    epoch {ep:3d}  val MAE {val_mae:.2f} ㎍/㎥")
model.load_state_dict(best_state)
print(f"    검증 MAE가 가장 낮았던 모델 사용 (val MAE {best:.2f})")

# ---------------------------------------------------------------
# 6) 테스트 평가: 며칠 뒤까지 쓸 만한가
# ---------------------------------------------------------------
with torch.no_grad():
    pred = model(T(Xte)).cpu().numpy() * y_sd + y_mu
    pv_raw = model(Xva_t).cpu().numpy() * y_sd + y_mu

# 치우침 보정: 검증 구간에서 며칠 뒤별로 평균 몇 ㎍/㎥ 높게(낮게) 냈는지 구해 둔다.
# 테스트 구간은 보지 않으므로 누수가 아니다.
true_va = np.stack([day_mean[b + 1:b + LEAD + 1] for b in Bva])
bias = np.array([float(np.mean((pv_raw[:, k] - true_va[:, k])[Mva[:, k]])) for k in range(LEAD)])
print(f"\n    검증 구간 치우침(예측-실제, ㎍/㎥): " + " ".join(f"{x:+.1f}" for x in bias))
# 검증 구간과 테스트 구간의 치우침 방향이 달라서(검증은 낮게, 테스트는 높게)
# 보정하면 오히려 나빠졌다. 보정값은 기록만 하고 예보에는 쓰지 않는다.
pred_fix = pred - bias
true = np.stack([day_mean[b + 1:b + LEAD + 1] for b in Bte])

train_mean = float(np.nanmean(day_mean[:d_train][day_ok[:d_train]]))
base_A = np.repeat(day_mean_in[Bte][:, None], LEAD, axis=1)                 # 오늘 평균 유지
base_B = np.full_like(true, train_mean)                                      # 학습 평균
base_C = np.repeat(np.stack([day_mean_in[b - 6:b + 1].mean() for b in Bte])[:, None],
                   LEAD, axis=1)                                             # 최근 7일 평균 유지


def lead_mae(p):
    return [float(np.abs(p[:, k] - true[:, k])[Mte[:, k]].mean()) for k in range(LEAD)]


def grade(v):
    return np.digitize(np.round(v), [15.5, 35.5, 75.5])


def grade_acc(p):
    return float((grade(p) == grade(true))[Mte].mean() * 100)


rows = {
    "LSTM": pred,
    "기준선A 오늘 평균 유지": base_A,
    "기준선B 학습기간 평균": base_B,
    "기준선C 최근 7일 평균 유지": base_C,
}
res = {k: lead_mae(v) for k, v in rows.items()}
test_bias = [float(np.mean((pred[:, k] - true[:, k])[Mte[:, k]])) for k in range(LEAD)]
fix_mae = lead_mae(pred_fix)
print("    테스트 치우침(예측-실제): " + " ".join(f"{x:+.1f}" for x in test_bias))
print("    [참고] 검증 치우침으로 보정했다면 MAE: " + " ".join(f"{x:.1f}" for x in fix_mae)
      + f"  평균 {np.mean(fix_mae):.1f} (쓰지 않음)")
print(f"\n[6] 테스트 {len(Bte)}개 기준일, 하루 평균 PM2.5 MAE (㎍/㎥)")
print("    " + " " * 26 + "".join(f"{k+1}일뒤 " for k in range(LEAD)) + " 평균  등급적중")
for k, v in res.items():
    print(f"    {k:26s}" + "".join(f"{x:5.1f} " for x in v)
          + f"{np.mean(v):5.1f}  {grade_acc(rows[k]):5.1f}%")

# ---------------------------------------------------------------
# 7) 저장
# ---------------------------------------------------------------
out = Path("results")
out.mkdir(exist_ok=True)
tag = (f"_{args.tag}" if args.tag else "") + (f"_s{args.seed}" if args.seed != 42 else "")

torch.save({"state": best_state, "mu": mu.tolist(), "sd": sd.tolist(),
            "features": FEATURES, "hidden": HIDDEN, "lead": LEAD,
            "days_in": DAYS_IN}, out / f"week_model{tag}.pt")

metrics = {
    "station": Path(args.csv).stem.replace("_clean", "").replace("_10y", "").replace("_near", ""),
    "seed": args.seed,
    "data_days": nd,
    "train_period": f"{days[0].date()} ~ {days[d_train-1].date()}",
    "val_period": f"{days[d_train].date()} ~ {days[d_val-1].date()}",
    "test_period": f"{days[d_val].date()} ~ {days[-1].date()}",
    "samples": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
    "best_val_mae": round(best, 3),
    "train_daily_mean": round(train_mean, 2),
    "lead_mae": {k: [round(x, 2) for x in v] for k, v in res.items()},
    "grade_acc": {k: round(grade_acc(v), 1) for k, v in rows.items()},
    "val_bias": [round(x, 2) for x in bias],
    "test_bias": [round(x, 2) for x in test_bias],
    "bias_fix_mae_not_used": [round(x, 2) for x in fix_mae],
}
with open(out / f"week_metrics{tag}.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

recs = []
for i, b in enumerate(Bte):
    for k in range(LEAD):
        recs.append({"base_day": days[b].date(), "lead": k + 1,
                     "target_day": days[b + k + 1].date(),
                     "actual": None if not Mte[i, k] else round(float(true[i, k]), 1),
                     "lstm": round(float(pred[i, k]), 1),
                     "base_A": round(float(base_A[i, k]), 1),
                     "base_C": round(float(base_C[i, k]), 1)})
pd.DataFrame(recs).to_csv(out / f"week_test_predictions{tag}.csv",
                          index=False, encoding="utf-8-sig")

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(1, LEAD + 1)
for k, v in res.items():
    ax.plot(x, v, marker="o", lw=2.5 if k == "LSTM" else 1.2, label=k)
ax.set_xlabel("며칠 뒤")
ax.set_ylabel("MAE (㎍/㎥)")
ax.set_title(f"며칠 뒤까지 맞히나 (테스트 {metrics['test_period']})")
ax.set_xticks(x)
ax.grid(alpha=.3)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(out / f"week_lead_mae{tag}.png", dpi=150)
print(f"\n[7] 저장: results/week_metrics{tag}.json, week_model{tag}.pt, "
      f"week_test_predictions{tag}.csv, week_lead_mae{tag}.png")
