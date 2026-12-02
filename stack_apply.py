# stack_apply.py
# 2단계 계산 (stack_cams.py 가 저장한 계수로). predict_week.py, recent_hindcast.py 가 같이 쓴다.
#
# 최종 = w × 2단계 + (1 - w) × LSTM 평균   (며칠 뒤별 w, 2단계가 없는 며칠 뒤는 LSTM 그대로)
# 계수는 두 벌: 그날 받은 CAMS가 5일 뒤까지 하루가 꽉 차면 m5, 아니면 m4 (새벽 실행은 보통 m4)

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from weather_feat import DAY_FEATS

# stack_cams.py 와 같은 정의: 상류 지점 농도 × 그쪽에서 부는 바람 세기
FLOW = {"flow_qingdao_w": ("cams_pm2_5_qingdao", "w"), "flow_yellowsea_w": ("cams_pm2_5_yellowsea", "w"),
        "flow_beijing_n": ("cams_pm2_5_beijing", "n"), "flow_baengnyeong_n": ("cams_pm2_5_baengnyeong", "n")}


@lru_cache(maxsize=4)
def load_cams_daily(path):
    c = pd.read_csv(path, encoding="utf-8-sig")
    c["day"] = pd.to_datetime(c["time"]).dt.normalize()
    cnt = c.dropna(subset=["pm2_5"]).groupby(["point", "day"]).size().unstack(0)
    vars_ = [v for v in ["pm2_5", "pm10", "dust", "aerosol_optical_depth"] if v in c]
    d = c.groupby(["point", "day"])[vars_].mean().unstack(0)
    d.columns = [f"cams_{v}_{p}" for v, p in d.columns]
    full = (cnt.reindex(d.index).fillna(0) >= 18)
    for col in d.columns:                                     # 하루 18시간 미만이면 그 지점 그날은 비움
        pt = col.split("_")[-1]
        if pt in full:
            d.loc[~full[pt].values, col] = np.nan
    return d


def obs_features(hourly, b, target="pm25"):
    """기준일 b 의 관측 특징 (hourly: time 인덱스, 대상 열·pm25_baengnyeong 열). 학습 때와 같은 방식."""
    hrs = pd.date_range(b + pd.Timedelta(hours=1), b + pd.Timedelta(days=1), freq="h")
    w = hourly.reindex(hrs).ffill()
    return {"obs_base": float(w[target].mean()), "obs_last6": float(w[target].iloc[-6:].mean()),
            "bn_base": float(w["pm25_baengnyeong"].mean()) if "pm25_baengnyeong" in w else np.nan,
            "bn_last6": float(w["pm25_baengnyeong"].iloc[-6:].mean()) if "pm25_baengnyeong" in w else np.nan}


class Stacker:
    def __init__(self, coef_path, cams_path, base):
        self.all = json.load(open(coef_path, encoding="utf-8"))
        self.target = self.all.get("target", "pm25")
        self.cams_main = "cams_pm2_5_iksan" if self.target == "pm25" else "cams_pm10_iksan"
        self.cams = load_cams_daily(cams_path)
        d5 = base + pd.Timedelta(days=5)
        has5 = "cams_pm2_5_iksan" in self.cams and not np.isnan(self.cams["cams_pm2_5_iksan"].get(d5, np.nan))
        self.name = "m5" if has5 and "m5" in self.all["sets"] else "m4"
        self.c = self.all["sets"][self.name]
        self.max_lead = self.c["cams_max_lead"]
        self.bias_days, self.bias_strength = self.c["bias_days"], self.c["bias_strength"]

    def _get(self, col, day):
        return self.cams[col].get(day, np.nan) if col in self.cams else np.nan

    def predict(self, b, p, wx, obs, allow=None):
        out, used = np.array(p, dtype=float).copy(), []
        for k in range(len(p)):
            cf = self.c["leads"].get(str(k + 1))
            if cf is None or (allow is not None and not allow[k]):
                used.append(False)
                continue
            t = b + pd.Timedelta(days=k + 1)
            cday = b + pd.Timedelta(days=min(k + 1, self.max_lead))
            w = dict(zip(DAY_FEATS, wx[k])) if wx is not None else {}
            row = {"base_pred": p[k], "cams_base": self._get(self.cams_main, b), **obs,
                   "wx_wind": w.get("wind", np.nan), "wx_u": w.get("wind_u", np.nan), "wx_v": w.get("wind_v", np.nan),
                   "wx_rain": w.get("rain", np.nan), "wx_humid": w.get("humid", np.nan),
                   "doy_sin": np.sin(2 * np.pi * t.dayofyear / 365.25),
                   "doy_cos": np.cos(2 * np.pi * t.dayofyear / 365.25)}
            for col in cf["cols"]:
                if col.startswith("cams_") and col != "cams_base":
                    row[col] = self._get(col, cday)
            for name, (col, d) in FLOW.items():
                if name in cf["cols"]:
                    cv = self._get(col, cday)
                    row[name] = cv * (max(row["wx_u"], 0) if d == "w" else max(-row["wx_v"], 0))
            x = np.array([row.get(cn, np.nan) for cn in cf["cols"]], dtype=float)
            if np.isnan(x).any():
                used.append(False)
                continue
            z = (x - np.array(cf["mean"])) / np.array(cf["scale"])
            st = max(cf["intercept"] + float(np.dot(cf["coef"], z)), 0)
            out[k] = cf["weight"] * st + (1 - cf["weight"]) * p[k]
            used.append(True)
        return np.clip(out, 0, None), used
