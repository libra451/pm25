# compare_same_test.py
# 1년치 모델과 8년치 모델을 같은 기간(1년치 모델의 테스트 기간)에서 비교한다.
#   python compare_same_test.py
import json
import numpy as np, pandas as pd, torch, torch.nn as nn

class WeekLSTM(nn.Module):
    def __init__(s, n, h, l):
        super().__init__(); s.lstm = nn.LSTM(n, h, batch_first=True); s.drop = nn.Dropout(0.2); s.fc = nn.Linear(h, l)
    def forward(s, x):
        o, _ = s.lstm(x); return s.fc(s.drop(o[:, -1, :]))

df = pd.read_csv("data/processed/모현동_10y_clean.csv", encoding="utf-8-sig", parse_dates=["time"])
df["day"] = (df["time"] - pd.Timedelta(hours=1)).dt.normalize()
df = df[df.groupby("day")["time"].transform("size") == 24]
days = sorted(df["day"].unique()); pos = {d: i for i, d in enumerate(days)}
real = df["pm25"].where(df["pm25_missing"] == 0)
dmean = real.groupby(df["day"]).mean(); dcnt = (df["pm25_missing"] == 0).groupby(df["day"]).sum()

T0, T1 = pd.Timestamp("2024-11-07"), pd.Timestamp("2024-12-31")
bases = [d for d in days if d + pd.Timedelta(days=1) >= T0 and d + pd.Timedelta(days=7) <= T1]
res = {}
for name, path in [("1년치 모델", "results/week_model.pt"), ("8년치 모델", "results/week_model_8y.pt")]:
    ck = torch.load(path, map_location="cpu")
    m = WeekLSTM(len(ck["features"]), ck["hidden"], ck["lead"]); m.load_state_dict(ck["state"]); m.eval()
    mu, sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)
    err = [[] for _ in range(7)]
    for b in bases:
        win = df[(df["day"] > b - pd.Timedelta(days=7)) & (df["day"] <= b)].sort_values("time")
        x = (win[ck["features"]].values.astype(np.float32) - mu) / sd
        with torch.no_grad():
            p = m(torch.tensor(x[None])).numpy()[0] * sd[0] + mu[0]
        for k in range(7):
            t = b + pd.Timedelta(days=k + 1)
            if dcnt.get(t, 0) >= 18:
                err[k].append(abs(p[k] - dmean[t]))
    res[name] = [float(np.mean(e)) for e in err]
print(f"같은 테스트 기간 {T0.date()} ~ {T1.date()}, 기준일 {len(bases)}개, MAE (㎍/㎥)")
print(" " * 12 + "".join(f"{k+1}일뒤 " for k in range(7)) + " 평균")
for k, v in res.items():
    print(f"{k:12s}" + "".join(f"{x:5.1f} " for x in v) + f"{np.mean(v):5.1f}")
json.dump({k: [round(x, 2) for x in v] for k, v in res.items()},
          open("results/week_compare_same_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
