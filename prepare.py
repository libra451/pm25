# prepare.py
# 원본 CSV를 학습용 데이터로 정리한다. 기상 자료가 있으면 같이 붙인다.
#
#   python prepare.py data/raw/iksan_2024.csv 모현동
#   python prepare.py data/raw/iksan_2024.csv 모현동 --weather data/raw/asos_gunsan_2024.csv
#   python prepare.py data/raw/모현동_3month.csv            (API 형식도 읽는다)
#
# 하는 일:
#   1. 형식을 자동으로 알아보고 컬럼 이름을 맞춘다
#   2. 24시 표기를 다음날 00시로 변환
#   3. 중복 시각 제거, 1시간 간격으로 빈 시각 채우기
#   4. 결측은 직전 시간 값으로 채우되, 채운 시점을 표시해 둔다
#   5. 기상 자료를 시각 기준으로 붙인다 (풍향은 sin/cos 두 개로 쪼갠다)
#   6. 시간대 / 요일 추가 후 data/processed/ 에 저장

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("src", help="대기질 원본 csv")
ap.add_argument("station", nargs="?", default=None, help="측정소명")
ap.add_argument("--weather", default=None, help="기상청 ASOS 시간자료 csv")
ap.add_argument("--tag", default=None, help="저장 파일 이름 앞부분 (기본: 측정소명)")
args = ap.parse_args()

src = Path(args.src)
station = args.station

df = pd.read_csv(src, encoding="utf-8-sig")
print(f"[1] {src.name}  {len(df):,}행")

# ---------------------------------------------------------------
# 1) 형식 판별
# ---------------------------------------------------------------
if "측정일시" in df.columns:
    FORMAT = "확정자료"
    TIME_COL, NAME_COL = "측정일시", "측정소명"
    RENAME = {"PM25": "pm25", "PM10": "pm10", "O3": "o3", "NO2": "no2"}
elif "dataTime" in df.columns:
    FORMAT = "API"
    TIME_COL, NAME_COL = "dataTime", "stationName"
    RENAME = {"pm25Value": "pm25", "pm10Value": "pm10",
              "o3Value": "o3", "no2Value": "no2"}
else:
    sys.exit(f"모르는 형식입니다. 컬럼: {list(df.columns)}")
print(f"    형식: {FORMAT}")

# ---------------------------------------------------------------
# 2) 측정소 고르기
# ---------------------------------------------------------------
if NAME_COL in df.columns:
    names = sorted(df[NAME_COL].dropna().unique())
    if station is None:
        if len(names) > 1:
            print(f"\n측정소가 여러 개입니다: {', '.join(map(str, names))}")
            sys.exit(f"하나를 골라 주세요.  예: python prepare.py {src} {names[0]}")
        station = names[0]
    if station not in names:
        sys.exit(f"'{station}' 없음. 있는 측정소: {', '.join(map(str, names))}")
    df = df[df[NAME_COL] == station]
    print(f"[2] 측정소 '{station}'  {len(df):,}행")

# ---------------------------------------------------------------
# 3) 시각 변환 - 두 형식 모두 24시를 다음날 00시로 바꾼다
# ---------------------------------------------------------------
if FORMAT == "확정자료":
    # 2024010124 = 2024-01-01 24시 = 2024-01-02 00시
    raw = df[TIME_COL].astype(str).str.strip()
    day = pd.to_datetime(raw.str[:8], format="%Y%m%d", errors="coerce")
    hour = pd.to_numeric(raw.str[8:10], errors="coerce")
    t = day + pd.to_timedelta(hour, unit="h")
else:
    def fix(s):
        s = str(s).strip()
        if s.endswith(" 24:00"):
            d = pd.to_datetime(s[:10], errors="coerce")
            return d + pd.Timedelta(days=1) if pd.notna(d) else pd.NaT
        return pd.to_datetime(s, errors="coerce")
    t = df[TIME_COL].map(fix)

df = df.assign(_t=t.values)
bad = df["_t"].isna().sum()
if bad:
    print(f"    시각을 못 읽은 {bad}행 제외")
    df = df[df["_t"].notna()]

# ---------------------------------------------------------------
# 4) 중복 제거, 숫자 변환
# ---------------------------------------------------------------
before = len(df)
df = df.sort_values("_t").drop_duplicates(subset="_t", keep="first")
if before != len(df):
    print(f"[3] 중복 {before - len(df)}행 제거")

out = pd.DataFrame({"time": df["_t"].values})
for src_col, new_col in RENAME.items():
    if src_col not in df.columns:
        sys.exit(f"컬럼 '{src_col}' 이 없습니다. 컬럼: {list(df.columns)}")
    out[new_col] = pd.to_numeric(df[src_col].replace("-", np.nan).values, errors="coerce")

# ---------------------------------------------------------------
# 5) 1시간 간격으로 빈 시각 채우기
# ---------------------------------------------------------------
out = out.set_index("time")
full = pd.date_range(out.index.min(), out.index.max(), freq="h")
added = len(full) - len(out)
out = out.reindex(full)
out.index.name = "time"
print(f"[4] 기간 {full.min()} ~ {full.max()}  ({len(full):,}시간)")
if added:
    print(f"    비어 있던 시각 {added}개를 행으로 추가")

print("\n[5] 채우기 전 결측률")
for c in out.columns:
    print(f"    {c:5s} {out[c].isna().mean() * 100:5.1f}%")

pm25_missing = out["pm25"].isna().astype(int)
filled = out.ffill().bfill()
filled["pm25_missing"] = pm25_missing.values
left = filled[["pm25", "pm10", "o3", "no2"]].isna().sum().sum()
print(f"    채운 뒤 남은 결측: {left}개")
print(f"    PM2.5를 채운 시점 {int(pm25_missing.sum()):,}개 (평가에서 제외됨)")

# ---------------------------------------------------------------
# 6) 기상 자료 붙이기
# ---------------------------------------------------------------
if args.weather:
    wpath = Path(args.weather)
    if not wpath.exists():
        # 같은 이름의 파일이 가까운 데 있는지 찾아본다
        name = wpath.name
        hints = [p for p in [Path(name), Path("data/raw") / name, Path("data") / name]
                 if p.exists()]
        msg = [f"기상 파일을 찾지 못했습니다: {wpath}",
               f"현재 폴더: {Path.cwd()}"]
        if hints:
            msg.append("")
            msg.append("같은 이름의 파일이 여기 있습니다. 이 경로로 다시 실행하세요:")
            for h in hints:
                msg.append(f"    --weather {h.as_posix()}")
        else:
            found = sorted(Path(".").glob("**/*ASOS*.csv"))[:5]
            if found:
                msg.append("")
                msg.append("ASOS로 보이는 파일을 찾았습니다:")
                for f in found:
                    msg.append(f"    --weather {f.as_posix()}")
            else:
                msg.append("")
                msg.append("기상청에서 받은 CSV를 data/raw 폴더에 넣고 다시 실행하세요.")
        sys.exit("\n".join(msg))

    for enc in ("cp949", "utf-8-sig", "utf-8"):
        try:
            w = pd.read_csv(wpath, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        sys.exit(f"{wpath} 의 한글 인코딩을 알아내지 못했습니다. "
                 "기상청에서 받은 원본 그대로인지 확인해 주세요.")

    tcol = next((c for c in w.columns if "일시" in str(c)), None)
    if tcol is None:
        sys.exit(f"기상 파일에 '일시' 컬럼이 없습니다. 컬럼: {list(w.columns)}")
    w["_t"] = pd.to_datetime(w[tcol], errors="coerce")
    w = w[w["_t"].notna()].sort_values("_t").drop_duplicates("_t").set_index("_t")

    spot = w["지점명"].iloc[0] if "지점명" in w.columns else "?"
    print(f"\n[6] 기상 자료 {wpath.name}  지점 {spot}  {len(w):,}행")
    print(f"    기간 {w.index.min()} ~ {w.index.max()}")

    # 쓸 변수: (원본 컬럼의 일부 문자열, 새 이름, 결측을 0으로 볼지)
    WANT = [("기온", "temp", False), ("풍속", "wind", False),
            ("습도", "humid", False), ("현지기압", "pres", False),
            ("전운량", "cloud", False), ("강수량", "rain", True),
            ("시정", "vis", False)]
    wx = pd.DataFrame(index=w.index)
    for key, name, zero in WANT:
        col = next((c for c in w.columns if str(c).startswith(key)
                    and "QC" not in str(c)), None)
        if col is None:
            print(f"    ! '{key}' 컬럼을 못 찾아 건너뜁니다")
            continue
        v = pd.to_numeric(w[col], errors="coerce")
        miss = v.isna().mean() * 100
        if zero:
            v = v.fillna(0.0)
            print(f"    {name:6s} ({col})  결측 {miss:.1f}% -> 0으로 채움")
        else:
            print(f"    {name:6s} ({col})  결측 {miss:.1f}%")
        wx[name] = v

    # 풍향은 각도라 그대로 쓰면 0도와 360도가 멀어 보인다. sin/cos로 쪼갠다.
    wd_col = next((c for c in w.columns if str(c).startswith("풍향")
                   and "QC" not in str(c)), None)
    if wd_col is not None:
        rad = np.deg2rad(pd.to_numeric(w[wd_col], errors="coerce"))
        wx["wind_sin"] = np.sin(rad)
        wx["wind_cos"] = np.cos(rad)
        print(f"    wind_sin / wind_cos  ({wd_col} 을 각도로 변환)")

    wx = wx.reindex(filled.index)
    before_rows = len(filled)
    filled = filled.join(wx, how="inner")
    # 기상 쪽 결측도 직전 값으로 채운다
    wcols = list(wx.columns)
    nan_before = filled[wcols].isna().sum().sum()
    filled[wcols] = filled[wcols].ffill().bfill()
    print(f"    붙인 뒤 {len(filled):,}행 (대기질 {before_rows:,}행 중 겹치는 구간)")
    if nan_before:
        print(f"    기상 결측 {nan_before}칸을 직전 값으로 채움")
    print(f"    추가된 열: {', '.join(wcols)}")

# ---------------------------------------------------------------
# 7) 시간대 / 요일 추가 후 저장
# ---------------------------------------------------------------
filled["hour"] = filled.index.hour
filled["dow"] = filled.index.dayofweek      # 월=0 ... 일=6

dst_dir = Path("data/processed")
dst_dir.mkdir(parents=True, exist_ok=True)
tag = args.tag or (str(station) if station else src.stem)
suffix = "_clean_wx" if args.weather else "_clean"
path = dst_dir / f"{tag}{suffix}.csv"
filled.to_csv(path, encoding="utf-8-sig")

print(f"\n[7] 저장: {path}  ({len(filled):,}행 x {len(filled.columns)}열)")
print(f"    열: {', '.join(filled.columns)}")
print(f"    PM2.5 평균 {filled['pm25'].mean():.1f}, "
      f"최소 {filled['pm25'].min():.0f}, 최대 {filled['pm25'].max():.0f} ㎍/㎥")
