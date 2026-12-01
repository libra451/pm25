# train.py
# 익산 PM2.5 N시간 뒤 예측: 기준선 vs LSTM
#
#   python train.py data/processed/모현동_clean.csv
#   python train.py data/processed/모현동_clean_wx.csv --weather
#   python train.py data/processed/모현동_clean_wx.csv --weather --perfect-forecast
#   python train.py data/processed/모현동_clean.csv --horizon 1
#
# 입력: 과거 48시간 (t-71 ~ t-24) 의 대기질 변수
#       --weather 를 주면 같은 구간의 기상 관측도 함께 넣는다
# 출력: HORIZON 시간 뒤(t 시점)의 pm25
#       예측 시점과 그 사이 값은 입력에 들어가지 않는다
#
# --perfect-forecast 는 t 시점의 '실제 관측' 기상을 추가로 넣는다.
#   실제 운용에서는 그 시점 기상을 알 수 없으므로 이것은 성능이 아니라
#   '기상 예보가 완벽했을 때의 상한'이다. 보고할 때 반드시 그렇게 밝혀야 한다.
#
# 분할: 시간순 학습 70 / 검증 15 / 테스트 15
# 정규화 기준(평균, 표준편차)은 학습 구간에서만 계산한다

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEQ_LEN = 48          # 과거 몇 시간을 볼지
EPOCHS = 60
BATCH = 32
HIDDEN = 64
LR = 1e-3
ap = argparse.ArgumentParser()
ap.add_argument("csv", help="prepare.py 가 만든 _clean csv")
ap.add_argument("--horizon", type=int, default=24, help="몇 시간 뒤를 맞힐지 (기본 24)")
ap.add_argument("--weather", action="store_true", help="과거 기상 변수도 입력에 넣는다")
ap.add_argument("--perfect-forecast", action="store_true",
                dest="perfect", help="예측 시점의 실제 기상도 넣는다 (상한 실험)")
ap.add_argument("--tag", default=None, help="결과 파일 이름 뒤에 붙일 꼬리말")
ap.add_argument("--seed", type=int, default=42, help="난수 씨드")
args = ap.parse_args()

SEED = args.seed
torch.manual_seed(SEED)
np.random.seed(SEED)

HORIZON = args.horizon
WX = ["temp", "wind", "humid", "pres", "cloud", "rain", "vis", "wind_sin", "wind_cos"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"예측 범위: {HORIZON}시간 뒤   장치: {device}")

# ---------------------------------------------------------------
# 1) 데이터 읽기
# ---------------------------------------------------------------
df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"]).set_index("time")
TARGET = "pm25"

FEATURES = ["pm25", "pm10", "o3", "no2", "hour", "dow"]
if args.weather:
    have = [c for c in WX if c in df.columns]
    if not have:
        raise SystemExit("--weather 를 줬는데 기상 열이 없습니다. "
                         "prepare.py 에 --weather 를 붙여 다시 만드세요.")
    FEATURES += have
    print(f"    과거 기상 {len(have)}개 포함: {', '.join(have)}")

# 예측 시점에 이미 알 수 있는 값 (달력은 항상 알 수 있다)
FUTURE = ["hour", "dow"]
if args.perfect:
    have = [c for c in WX if c in df.columns]
    if not have:
        raise SystemExit("--perfect-forecast 를 줬는데 기상 열이 없습니다.")
    FUTURE += have
    print(f"    [상한 실험] 예측 시점의 실제 기상 {len(have)}개를 추가로 입력")
    print("    주의: 실제 운용 성능이 아니라 '예보가 완벽할 때'의 상한입니다")

data = df[FEATURES].values.astype(np.float32)
fut_data = df[FUTURE].values.astype(np.float32)
times = df.index

MODE = ("기본" if not args.weather else
        ("기상+완벽예보가정" if args.perfect else "기상"))
TAG = args.tag or ("base" if not args.weather else
                   ("wx_perfect" if args.perfect else "wx"))
print(f"[1] {len(df)}시간  {times.min()} ~ {times.max()}   구성: {MODE}")

# ---------------------------------------------------------------
# 2) 시간순 분할 (무작위 분할 금지)
# ---------------------------------------------------------------
n = len(data)
i_train = int(n * 0.70)
i_val = int(n * 0.85)
print(f"[2] 학습 {i_train}시간 / 검증 {i_val - i_train}시간 / 테스트 {n - i_val}시간")
print(f"    학습   {times[0]} ~ {times[i_train-1]}")
print(f"    검증   {times[i_train]} ~ {times[i_val-1]}")
print(f"    테스트 {times[i_val]} ~ {times[n-1]}")

# ---------------------------------------------------------------
# 3) 정규화 - 평균과 표준편차는 학습 구간에서만 계산
# ---------------------------------------------------------------
mu = data[:i_train].mean(axis=0)
sd = data[:i_train].std(axis=0)
sd[sd == 0] = 1.0
scaled = (data - mu) / sd

fmu = fut_data[:i_train].mean(axis=0)
fsd = fut_data[:i_train].std(axis=0)
fsd[fsd == 0] = 1.0
fut_scaled = (fut_data - fmu) / fsd

pm25_mu, pm25_sd = mu[FEATURES.index(TARGET)], sd[FEATURES.index(TARGET)]
print(f"[3] 정규화 기준(학습 구간): PM2.5 평균 {pm25_mu:.2f}, 표준편차 {pm25_sd:.2f}")


# ---------------------------------------------------------------
# 4) 시퀀스 만들기: t-47..t 를 보고 t+1 의 pm25를 맞춘다
# ---------------------------------------------------------------
def make_seq(start, end):
    """target 시점 t 가 [start, end) 안에 오는 샘플만 만든다.
    과거 입력은 t-HORIZON 시각까지의 48시간이다 (그 이후는 쓰지 않는다).
    F 는 t 시점에 이미 알 수 있는 값들이다."""
    X, F, y, idx = [], [], [], []
    first = max(start, HORIZON + SEQ_LEN - 1)
    for t in range(first, end):
        lo = t - HORIZON - SEQ_LEN + 1
        hi = t - HORIZON + 1
        X.append(scaled[lo:hi])
        F.append(fut_scaled[t])
        y.append(scaled[t, FEATURES.index(TARGET)])
        idx.append(t)
    return (np.array(X, dtype=np.float32),
            np.array(F, dtype=np.float32),
            np.array(y, dtype=np.float32),
            np.array(idx))


Xtr, Ftr, ytr, _ = make_seq(0, i_train)
Xva, Fva, yva, _ = make_seq(i_train, i_val)
Xte, Fte, yte, ite = make_seq(i_val, n)
print(f"[4] 샘플 수 - 학습 {len(Xtr)} / 검증 {len(Xva)} / 테스트 {len(Xte)}")
print(f"    과거 입력 {Xtr.shape[1]}시간 × {Xtr.shape[2]}변수, "
      f"예측시점 기지값 {Ftr.shape[1]}개")

# ---------------------------------------------------------------
# 5) 기준선: 직전 값을 그대로 다음 시간 예측값으로 쓴다
# ---------------------------------------------------------------
true_te = data[ite, FEATURES.index(TARGET)]               # 실제 t 시점 pm25
naive_te = data[ite - HORIZON, FEATURES.index(TARGET)]    # HORIZON 시간 전 값

# 원래 결측이라 채워 넣은 시점은 평가에서 뺀다 (실제 측정값이 아니므로)
if "pm25_missing" in df.columns:
    valid = df["pm25_missing"].values[ite] == 0
else:
    valid = np.ones(len(ite), dtype=bool)
print(f"\n[5] 테스트 {len(ite)}시간 중 실제 측정값 {valid.sum()}시간으로 평가 "
      f"(채운 {len(ite) - valid.sum()}시간 제외)")

naive_mae = np.abs(true_te[valid] - naive_te[valid]).mean()
naive_rmse = np.sqrt(((true_te[valid] - naive_te[valid]) ** 2).mean())
NAIVE_NAME = ("직전 값 그대로" if HORIZON == 1
              else f"{HORIZON}시간 전 값 그대로")
print(f"    기준선 A({NAIVE_NAME})  MAE {naive_mae:.2f}  RMSE {naive_rmse:.2f} ㎍/㎥")

# 기준선 B: 학습 구간 평균을 항상 그대로 찍는다.
# 아무 정보도 쓰지 않는 예측이므로, 모델이 이것보다 나쁘면
# 데이터에서 아무것도 배우지 못했다는 뜻이다.
train_mean = float(data[:i_train, FEATURES.index(TARGET)].mean())
mean_te = np.full_like(true_te, train_mean)
mean_mae = np.abs(true_te[valid] - mean_te[valid]).mean()
mean_rmse = np.sqrt(((true_te[valid] - mean_te[valid]) ** 2).mean())
print(f"    기준선 B(항상 학습 평균 {train_mean:.1f})  "
      f"MAE {mean_mae:.2f}  RMSE {mean_rmse:.2f} ㎍/㎥")


# ---------------------------------------------------------------
# 6) LSTM
# ---------------------------------------------------------------
class LSTMModel(nn.Module):
    """과거 48시간을 LSTM으로 요약하고, 예측 시점에 이미 아는 값을 뒤에 이어 붙인다."""

    def __init__(self, n_feat, hidden, n_future):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden + n_future, 1)

    def forward(self, x, f):
        out, _ = self.lstm(x)
        h = torch.cat([out[:, -1, :], f], dim=1)
        return self.fc(h).squeeze(-1)


model = LSTMModel(len(FEATURES), HIDDEN, len(FUTURE)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR)
lossfn = nn.MSELoss()

Xtr_t = torch.tensor(Xtr).to(device)
Ftr_t = torch.tensor(Ftr).to(device)
ytr_t = torch.tensor(ytr).to(device)
Xva_t = torch.tensor(Xva).to(device)
Fva_t = torch.tensor(Fva).to(device)
yva_t = torch.tensor(yva).to(device)
Xte_t = torch.tensor(Xte).to(device)
Fte_t = torch.tensor(Fte).to(device)

print(f"\n[6] 학습 시작 (에폭 {EPOCHS})")
best_val = float("inf")
best_state = None
for ep in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xtr_t), device=device)
    total = 0.0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i + BATCH]
        opt.zero_grad()
        loss = lossfn(model(Xtr_t[b], Ftr_t[b]), ytr_t[b])
        loss.backward()
        opt.step()
        total += loss.item() * len(b)

    model.eval()
    with torch.no_grad():
        pv = model(Xva_t, Fva_t)
        val_mae = (torch.abs(pv - yva_t).mean().item()) * pm25_sd
    if val_mae < best_val:
        best_val = val_mae
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if ep % 10 == 0 or ep == 1:
        print(f"    epoch {ep:3d}  train loss {total/len(perm):.4f}  "
              f"val MAE {val_mae:.2f} ㎍/㎥")

model.load_state_dict(best_state)
print(f"    검증 MAE가 가장 낮았던 모델 사용 (val MAE {best_val:.2f})")

# ---------------------------------------------------------------
# 7) 테스트 평가
# ---------------------------------------------------------------
model.eval()
with torch.no_grad():
    pred_scaled = model(Xte_t, Fte_t).cpu().numpy()
pred_te = pred_scaled * pm25_sd + pm25_mu

lstm_mae = np.abs(true_te[valid] - pred_te[valid]).mean()
lstm_rmse = np.sqrt(((true_te[valid] - pred_te[valid]) ** 2).mean())

print(f"\n[7] 테스트 구간 성능 - {HORIZON}시간 뒤 예측 (실제 측정값 {valid.sum()}시간)")
print(f"    {'모델':<26}{'MAE':>7}{'RMSE':>8}")
print(f"    {'-' * 41}")
print(f"    {'기준선 A ' + NAIVE_NAME:<26}{naive_mae:>7.2f}{naive_rmse:>8.2f}")
print(f"    {'기준선 B 항상 학습 평균':<26}{mean_mae:>7.2f}{mean_rmse:>8.2f}")
print(f"    {'LSTM':<26}{lstm_mae:>7.2f}{lstm_rmse:>8.2f}")
print()
for label, base in [("기준선 A", naive_mae), ("기준선 B", mean_mae)]:
    diff = (base - lstm_mae) / base * 100
    verdict = "LSTM이 나음" if diff > 0 else "LSTM이 나쁨"
    print(f"    {label} 대비 MAE {diff:+.1f}%  ({verdict})")
if lstm_mae >= mean_mae:
    print("    ! LSTM이 '항상 평균 찍기'보다 나쁩니다. "
          "입력에 예측에 쓸 정보가 부족하다는 신호입니다.")


# ---------------------------------------------------------------
# 7-2) 환경부 등급으로 바꿔서 보기
#      좋음 0~15 / 보통 16~35 / 나쁨 36~75 / 매우나쁨 76~
# ---------------------------------------------------------------
BINS = [16, 36, 76]
GRADES = ["좋음", "보통", "나쁨", "매우나쁨"]


def to_grade(v):
    return np.digitize(v, BINS)


g_true = to_grade(true_te[valid])
bad = g_true >= 2          # 나쁨 이상
print(f"\n[7-2] 등급으로 보면 (실제: "
      + ", ".join(f"{GRADES[i]} {int((g_true == i).sum())}시간" for i in range(4)) + ")")
print(f"    {'모델':<26}{'등급적중':>9}{'나쁨포착':>9}")
print(f"    {'-' * 44}")
grade_stats = {}
for label, pred in [(f"기준선 A {NAIVE_NAME}", naive_te),
                    ("기준선 B 항상 학습 평균", mean_te),
                    ("LSTM", pred_te)]:
    g_pred = to_grade(pred[valid])
    acc = float((g_true == g_pred).mean() * 100)
    caught = float(((g_pred >= 2) & bad).sum() / max(bad.sum(), 1) * 100)
    print(f"    {label:<26}{acc:>8.1f}%{caught:>8.1f}%")
    grade_stats[label] = {"grade_acc": round(acc, 1), "bad_recall": round(caught, 1)}
print(f"    나쁨 포착 = 실제 나쁨 이상이었던 {int(bad.sum())}시간 중 몇 %를 나쁨 이상으로 예측했는지")

# ---------------------------------------------------------------
# 8) 그래프
# ---------------------------------------------------------------
Path("results").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(13, 4.5))
tt = times[ite]
ax.plot(tt, true_te, label="Actual", linewidth=1.4, color="#333333")
ax.plot(tt, pred_te, label="LSTM", linewidth=1.2, color="#d9480f")
ax.plot(tt, naive_te, label=f"Persistence (-{HORIZON}h)", linewidth=0.9, color="#868e96", alpha=0.7)
ax.set_title(f"PM2.5 {HORIZON}-hour-ahead forecast (test set)   "
             f"LSTM MAE={lstm_mae:.2f}  Persistence MAE={naive_mae:.2f}")
ax.set_ylabel("PM2.5 (ug/m3)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
PNG = f"results/test_prediction_{TAG}.png"
fig.savefig(PNG, dpi=140)
print(f"\n[8] 그래프 저장: {PNG}")

pd.DataFrame({
    "time": tt,
    "actual": true_te,
    "lstm": pred_te,
    "persistence": naive_te,
    "meanbase": mean_te,
    "is_filled": (~valid).astype(int),   # 1이면 결측을 채운 시점 (평가 제외)
}).to_csv(f"results/test_predictions_{TAG}.csv", index=False, encoding="utf-8-sig")
print(f"    예측값 저장: results/test_predictions_{TAG}.csv")

# 대시보드와 보고서에서 그대로 쓸 수 있도록 지표를 파일로 남긴다
summary = {
    "station": Path(args.csv).stem.split("_")[0],
    "config": MODE,
    "tag": TAG,
    "data_start": str(times[0]),
    "data_end": str(times[-1]),
    "total_hours": int(n),
    "train_hours": int(i_train),
    "val_hours": int(i_val - i_train),
    "test_hours": int(n - i_val),
    "train_samples": int(len(Xtr)),
    "test_samples_evaluated": int(valid.sum()),
    "horizon": HORIZON,
    "naive_name": NAIVE_NAME,
    "seq_len": SEQ_LEN,
    "features": FEATURES,
    "epochs": EPOCHS,
    "seed": SEED,
    "hidden": HIDDEN,
    "best_val_mae": round(float(best_val), 3),
    "persistence_mae": round(float(naive_mae), 3),
    "persistence_rmse": round(float(naive_rmse), 3),
    "train_mean": round(train_mean, 2),
    "meanbase_mae": round(float(mean_mae), 3),
    "meanbase_rmse": round(float(mean_rmse), 3),
    "lstm_mae": round(float(lstm_mae), 3),
    "lstm_rmse": round(float(lstm_rmse), 3),
    "grade_stats": grade_stats,
}
with open(f"results/metrics_{TAG}.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"    성능 지표 저장: results/metrics_{TAG}.json")

torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd,
            "features": FEATURES, "seq_len": SEQ_LEN, "horizon": HORIZON},
           f"results/lstm_model_{TAG}.pt")
print(f"    모델 저장: results/lstm_model_{TAG}.pt")
