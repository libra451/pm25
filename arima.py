# arima.py
# ARIMA 베이스라인: LSTM과 똑같은 테스트 구간을 N시간 앞 예측하고 비교한다.
#
#   python arima.py data/processed/모현동_clean.csv
#
# 예측 범위는 results/metrics.json 의 horizon 값을 따라간다.
# train.py 를 먼저 돌려야 같은 조건으로 비교된다.

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("csv", help="prepare.py 가 만든 _clean csv")
ap.add_argument("--tag", default="base",
                help="어느 train.py 실행 결과에 합칠지 (기본 base)")
cli = ap.parse_args()
TAG = cli.tag

df = pd.read_csv(cli.csv, encoding="utf-8-sig", parse_dates=["time"]).set_index("time")
y = df["pm25"].values.astype(float)
times = df.index
n = len(y)

# 예측 범위는 train.py 가 남긴 값을 따른다
mpath = Path(f"results/metrics_{TAG}.json")
if not mpath.exists():
    have = sorted(q.stem.replace("metrics_", "") for q in Path("results").glob("metrics_*.json"))
    sys.exit(f"{mpath} 가 없습니다. train.py 를 --tag {TAG} 로 먼저 돌리세요.\n"
             + (f"지금 있는 꼬리말: {', '.join(have)}" if have else ""))
metrics = json.loads(mpath.read_text(encoding="utf-8"))
H = int(metrics.get("horizon", 24))

# train.py 와 똑같이 나눈다
i_train = int(n * 0.70)
i_val = int(n * 0.85)
SEQ_LEN = 48
test_idx = np.arange(max(i_val, H + SEQ_LEN - 1), n)

print(f"[1] 전체 {n}시간 / 테스트 {len(test_idx)}시간 / 예측 범위 {H}시간 뒤")
print(f"    테스트 {times[test_idx[0]]} ~ {times[test_idx[-1]]}")

# ---------------------------------------------------------------
# 2) 차수 고르기 - 학습 구간에서 AIC가 가장 낮은 것
#    (p,d,q) = 자기회귀 차수, 차분 횟수, 이동평균 차수
# ---------------------------------------------------------------
train_y = y[:i_train]
candidates = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (2, 0, 2), (1, 1, 1)]
best = None
print("\n[2] 차수 후보 비교 (학습 구간 AIC)")
for order in candidates:
    try:
        res = ARIMA(train_y, order=order).fit()
        print(f"    ARIMA{order}  AIC {res.aic:9.1f}")
        if best is None or res.aic < best[1]:
            best = (order, res.aic)
    except Exception as e:
        print(f"    ARIMA{order}  실패: {e}")

order = best[0]
print(f"    -> 선택: ARIMA{order}")

# ---------------------------------------------------------------
# 3) 테스트 구간을 한 시간씩 걸어가며 H시간 앞 예측
#    t 시점을 맞힐 때 t-H 까지의 실제값만 쓴다 (미래 값 사용 안 함)
# ---------------------------------------------------------------
print(f"\n[3] {H}시간 앞 예측 {len(test_idx)}회")
history = list(y[:test_idx[0] - H + 1])     # t-H 까지
preds = []
res = ARIMA(history, order=order).fit()

for k, t in enumerate(test_idx):
    # H스텝 앞까지 내다보고 그 마지막 값이 t 시점 예측치
    preds.append(float(res.forecast(steps=H)[H - 1]))
    # 한 시간치 실제값을 추가해 상태만 갱신 (재적합 안 함 - 빠르다)
    res = res.append([y[t - H + 1]], refit=False)
    if (k + 1) % 100 == 0:
        print(f"    {k + 1}/{len(test_idx)}")

preds = np.array(preds)
actual = y[test_idx]

# ---------------------------------------------------------------
# 4) 평가 - 결측을 채운 시점은 제외
# ---------------------------------------------------------------
if "pm25_missing" in df.columns:
    valid = df["pm25_missing"].values[test_idx] == 0
else:
    valid = np.ones(len(test_idx), dtype=bool)

arima_mae = np.abs(actual[valid] - preds[valid]).mean()
arima_rmse = np.sqrt(((actual[valid] - preds[valid]) ** 2).mean())
print(f"\n[4] ARIMA{order}  MAE {arima_mae:.2f}  RMSE {arima_rmse:.2f} ㎍/㎥ "
      f"(실제 측정값 {valid.sum()}시간)")

# ---------------------------------------------------------------
# 5) 세 모델 비교표
# ---------------------------------------------------------------
Path("results").mkdir(exist_ok=True)
pred_path = Path(f"results/test_predictions_{TAG}.csv")
if pred_path.exists():
    pred_df = pd.read_csv(pred_path, parse_dates=["time"], encoding="utf-8-sig")
    pred_df["arima"] = preds
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    print(f"    ARIMA 예측값을 {pred_path} 에 추가")

metrics["arima_order"] = list(order)
metrics["arima_mae"] = round(float(arima_mae), 3)
metrics["arima_rmse"] = round(float(arima_rmse), 3)
mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"\n[5] 테스트 구간 성능 비교 - {H}시간 뒤 예측")
print(f"    {'모델':<22}{'MAE':>8}{'RMSE':>8}")
print(f"    {'-'*38}")
naive_name = metrics.get("naive_name", f"{H}시간 전 값 그대로")
rows = [(f"기준선 A {naive_name}", metrics.get("persistence_mae"), metrics.get("persistence_rmse")),
        ("기준선 B 항상 학습 평균", metrics.get("meanbase_mae"), metrics.get("meanbase_rmse")),
        (f"ARIMA{order}", arima_mae, arima_rmse),
        ("LSTM", metrics.get("lstm_mae"), metrics.get("lstm_rmse"))]
for name, mae, rmse in rows:
    if mae is None:
        print(f"    {name:<26}{'(train.py 먼저 실행)':>16}")
    else:
        print(f"    {name:<26}{mae:>8.2f}{rmse:>8.2f}")

mb = metrics.get("meanbase_mae")
if mb is not None and arima_mae >= mb:
    print("\n    ! ARIMA가 '항상 평균 찍기'보다 나쁩니다.")
elif mb is not None:
    print(f"\n    ARIMA는 '항상 평균 찍기'보다 MAE {(mb - arima_mae) / mb * 100:+.1f}%")

# 등급으로 보면 ARIMA는 나쁨을 몇 번 불렀나
BINS = [16, 36, 76]
g_true = np.digitize(actual[valid], BINS)
g_pred = np.digitize(preds[valid], BINS)
bad = g_true >= 2
print(f"    등급 적중 {(g_true == g_pred).mean() * 100:.1f}%  ·  "
      f"나쁨 {int(bad.sum())}시간 중 {((g_pred >= 2) & bad).sum() / max(bad.sum(), 1) * 100:.1f}% 포착  ·  "
      f"예측 최대 {preds[valid].max():.1f}")

print(f"\n    지표 저장: {mpath}")
