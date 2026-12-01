# noise_test.py
# "완벽 예보 가정"으로 학습한 모델에, 예보 오차를 흉내 낸 잡음을 섞어
# 실제 운용에서 성능이 얼마나 떨어지는지 가늠한다.
#
#   python noise_test.py
#   python noise_test.py --tag wxp_s1
#
# 학습은 그대로 두고 테스트 입력만 흔든다. 과거 예보 기록이 없어도
# "예보가 이만큼 틀리면 성능은 이만큼" 을 그릴 수 있다.
#
# 주의: 여기 잡음 크기는 가정이다. 실제 기상청 예보 오차와 같다고
#       주장하면 안 되고, 민감도를 보는 용도로만 쓴다.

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

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="wxp_s1", help="완벽예보 가정으로 학습한 결과의 꼬리말")
ap.add_argument("--csv", default="data/processed/모현동_clean_wx.csv")
ap.add_argument("--repeats", type=int, default=20, help="잡음 수준마다 몇 번 반복할지")
args = ap.parse_args()

mpath = Path(f"results/metrics_{args.tag}.json")
wpath = Path(f"results/lstm_model_{args.tag}.pt")
if not mpath.exists() or not wpath.exists():
    have = sorted(q.stem.replace("metrics_", "") for q in Path("results").glob("metrics_*.json"))
    raise SystemExit(
        f"{args.tag} 결과가 없습니다.\n"
        "먼저 완벽예보 가정으로 학습하세요:\n"
        "  python train.py data/processed/모현동_clean_wx.csv "
        "--weather --perfect-forecast --tag wxp_s1 --seed 1\n"
        + (f"지금 있는 꼬리말: {', '.join(have)}" if have else ""))

M = json.loads(mpath.read_text(encoding="utf-8"))
if "완벽예보" not in M.get("config", ""):
    raise SystemExit(f"'{args.tag}' 는 완벽예보 가정 결과가 아닙니다 (구성: {M.get('config')}).")

ck = torch.load(wpath, map_location="cpu", weights_only=False)
FEATURES, SEQ_LEN, HORIZON = ck["features"], ck["seq_len"], ck["horizon"]
mu, sd = ck["mu"], ck["sd"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv(args.csv, encoding="utf-8-sig", parse_dates=["time"]).set_index("time")
WX = ["temp", "wind", "humid", "pres", "cloud", "rain", "vis", "wind_sin", "wind_cos"]
FUTURE = ["hour", "dow"] + [c for c in WX if c in df.columns]

data = df[FEATURES].values.astype(np.float32)
fut = df[FUTURE].values.astype(np.float32)
n = len(data)
i_train, i_val = int(n * 0.70), int(n * 0.85)

scaled = (data - mu) / sd
fmu = fut[:i_train].mean(axis=0)
fsd = fut[:i_train].std(axis=0)
fsd[fsd == 0] = 1.0

ti = FEATURES.index("pm25")
pm_mu, pm_sd = mu[ti], sd[ti]

X, F, idx = [], [], []
for t in range(max(i_val, HORIZON + SEQ_LEN - 1), n):
    X.append(scaled[t - HORIZON - SEQ_LEN + 1:t - HORIZON + 1])
    F.append(fut[t])
    idx.append(t)
X = torch.tensor(np.array(X, dtype=np.float32)).to(device)
F_raw = np.array(F, dtype=np.float32)
idx = np.array(idx)
true = data[idx, ti]
valid = df["pm25_missing"].values[idx] == 0


class LSTMModel(nn.Module):
    def __init__(self, n_feat, hidden, n_future):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden + n_future, 1)

    def forward(self, x, f):
        out, _ = self.lstm(x)
        return self.fc(torch.cat([out[:, -1, :], f], dim=1)).squeeze(-1)


model = LSTMModel(len(FEATURES), M["hidden"], len(FUTURE)).to(device)
model.load_state_dict(ck["state_dict"])
model.eval()


def run(Fr):
    with torch.no_grad():
        Ft = torch.tensor((Fr - fmu) / fsd, dtype=torch.float32).to(device)
        p = model(X, Ft).cpu().numpy() * pm_sd + pm_mu
    return float(np.abs(true[valid] - p[valid]).mean())


# 잡음 1.0배일 때 각 변수에 더할 표준편차 (24시간 예보가 흔히 틀리는 정도를 가정)
BASE = {"temp": 1.5, "wind": 1.0, "humid": 8.0, "pres": 1.5,
        "cloud": 2.0, "rain": 0.5, "vis": 300.0,
        "wind_sin": 0.25, "wind_cos": 0.25}
cols = {c: FUTURE.index(c) for c in WX if c in FUTURE}

print(f"모델: {args.tag}  ({M['config']}, 씨드 {M.get('seed')})")
print(f"테스트 {valid.sum()}시간\n")
print("잡음 1.0배 기준 (각 변수에 더하는 표준편차)")
print("   " + ", ".join(f"{c} ±{BASE[c]}" for c in cols))
print()

mae0 = run(F_raw)
print(f"{'잡음 배율':>9}{'MAE 평균':>10}{'최소':>8}{'최대':>8}   비고")
print("-" * 54)
print(f"{'0.0':>9}{mae0:>10.2f}{mae0:>8.2f}{mae0:>8.2f}   완벽 예보 가정 (상한)")

LEVELS = [0.5, 1.0, 1.5, 2.0, 3.0]
rng = np.random.default_rng(0)
rows = [(0.0, mae0, mae0, mae0)]
for lv in LEVELS:
    vals = []
    for _ in range(args.repeats):
        Fn = F_raw.copy()
        for c, j in cols.items():
            Fn[:, j] = Fn[:, j] + rng.normal(0, BASE[c] * lv, size=len(Fn))
        if "rain" in cols:
            Fn[:, cols["rain"]] = np.clip(Fn[:, cols["rain"]], 0, None)
        if "humid" in cols:
            Fn[:, cols["humid"]] = np.clip(Fn[:, cols["humid"]], 0, 100)
        vals.append(run(Fn))
    v = np.array(vals)
    rows.append((lv, v.mean(), v.min(), v.max()))
    print(f"{lv:>9.1f}{v.mean():>10.2f}{v.min():>8.2f}{v.max():>8.2f}")

nb = M["persistence_mae"]
mb = M["meanbase_mae"]
print()
print(f"기준선 A ({M.get('naive_name', '24시간 전 값')})  {nb:.2f}")
print(f"기준선 B (항상 평균)                {mb:.2f}")
print()
over = [r for r in rows if r[1] >= mb]
if over:
    print(f"잡음 {over[0][0]:.1f}배부터 기준선 B(항상 평균)와 같아지거나 나빠집니다.")
else:
    print(f"잡음 {LEVELS[-1]:.1f}배까지도 기준선 B보다 낫습니다.")

# ---------------------------------------------------------------
Path("results").mkdir(exist_ok=True)
lv = [r[0] for r in rows]
mean = [r[1] for r in rows]
lo = [r[2] for r in rows]
hi = [r[3] for r in rows]

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.fill_between(lv, lo, hi, color="#ff922b", alpha=0.2)
ax.plot(lv, mean, "o-", color="#d9480f", linewidth=2, label="LSTM (forecast weather)")
ax.axhline(mb, color="#868e96", linestyle="--", linewidth=1.3,
           label=f"Mean baseline  {mb:.2f}")
ax.axhline(nb, color="#adb5bd", linestyle=":", linewidth=1.3,
           label=f"Persistence baseline  {nb:.2f}")
ax.set_xlabel("Weather forecast error (x assumed level)")
ax.set_ylabel("Test MAE (ug/m3)")
ax.set_title("How much weather forecast error can the model tolerate?")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
out = f"results/noise_sensitivity_{args.tag}.png"
fig.savefig(out, dpi=140)
print(f"\n그래프 저장: {out}")

pd.DataFrame(rows, columns=["noise_level", "mae_mean", "mae_min", "mae_max"]).to_csv(
    f"results/noise_sensitivity_{args.tag}.csv", index=False, encoding="utf-8-sig")
print(f"표 저장: results/noise_sensitivity_{args.tag}.csv")
print("\n잡음 크기는 가정입니다. 실제 기상청 예보 오차와 같다고 보고하면 안 됩니다.")
