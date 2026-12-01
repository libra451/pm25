# build_near.py
# 주변 측정소의 PM2.5를 모현동 학습 자료 옆에 열로 붙인다.
#
#   python build_near.py
#   → data/processed/모현동_near_clean.csv
#
# 쓰는 측정소: 2017~2024년 내내 PM2.5 측정률이 높은 곳만 골랐다.
#   백령도(인천 옹진, 멀리 북서쪽), 신풍동(군산, 서쪽), 부안읍(남서 해안),
#   요촌동(김제, 남서), 팔복동(전주, 동쪽)
#
# 빈 값 처리: 24시간까지는 직전 값으로 채우고, 그보다 긴 공백은
#            같은 시각 모현동 값으로 채운다 (가까운 지역이라 대신 쓸 만하다고 봤다).

from pathlib import Path

import numpy as np
import pandas as pd

STATIONS = {                 # 측정소명: 열 이름
    "백령도": "pm25_baengnyeong",
    "신풍동(군산)": "pm25_gunsan",
    "부안읍": "pm25_buan",
    "요촌동": "pm25_gimje",
    "팔복동": "pm25_jeonju",
}


def to_time(s):
    """확정자료 측정일시 2024010124 → 2024-01-02 00:00"""
    s = s.astype(str).str.strip().str[:10]
    day = pd.to_datetime(s.str[:8], format="%Y%m%d", errors="coerce")
    return day + pd.to_timedelta(pd.to_numeric(s.str[8:10], errors="coerce"), unit="h")


if __name__ == "__main__":
    base = pd.read_csv("data/processed/모현동_10y_clean.csv", encoding="utf-8-sig",
                       parse_dates=["time"]).set_index("time")
    raw = pd.read_csv("data/raw/near_all.csv", encoding="utf-8-sig", dtype=str)
    raw = raw[raw["측정소명"].isin(STATIONS)]
    raw["time"] = to_time(raw["측정일시"])
    raw["v"] = pd.to_numeric(raw["PM25"], errors="coerce")
    wide = (raw.dropna(subset=["time"]).drop_duplicates(["측정소명", "time"])
               .pivot(index="time", columns="측정소명", values="v")
               .rename(columns=STATIONS).reindex(base.index))

    print("측정소별 빈 값 (2017년 이후)")
    after = wide.index >= "2017-01-01"
    for c in STATIONS.values():
        miss = wide.loc[after, c].isna().mean() * 100
        wide[c] = wide[c].ffill(limit=24)
        long_gap = wide.loc[after, c].isna().mean() * 100
        wide[c] = wide[c].fillna(base["pm25"])
        print(f"  {c:18s} 빈 값 {miss:4.1f}% → 24시간 넘는 공백 {long_gap:4.1f}% 는 모현동 값으로 채움")

    out = base.join(wide)
    dst = Path("data/processed/모현동_near_clean.csv")
    out.to_csv(dst, encoding="utf-8-sig")
    print(f"저장: {dst}  {len(out):,}행  열: {', '.join(out.columns)}")
