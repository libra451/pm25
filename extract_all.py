# extract_all.py
# 여러 해의 최종확정 측정자료 엑셀에서 익산 측정소 자료만 뽑는다.
# 해마다 열 이름이 달라서(망 열 유무, "O3" / "오존(O3)") 첫 줄의 이름을 보고 열을 찾는다.
#
#   python extract_all.py "한국환경공단_에어코리아_최종확정 측정자료_20181231.xlsx"
#   python extract_all.py --merge          → 다 뽑은 뒤 data/raw/iksan_all.csv 로 합치기
#   python extract_all.py "<엑셀>" --regions 군산,김제,전주 --name near   → 다른 지역 (data/raw/parts_near/)
#   python extract_all.py --merge --name near                              → data/raw/near_all.csv
#
# 시트 하나를 끝낼 때마다 data/raw/parts/ 에 저장하므로, 중간에 멈춰도
# 다시 실행하면 끝난 시트는 건너뛰고 이어서 한다.
# --budget 120 을 주면 120초가 지나면 새 시트를 시작하지 않고 멈춘다.

import argparse
import csv
import glob
import os
import time
from pathlib import Path

REGION = "익산"
OUT_COLS = ["지역", "망", "측정소코드", "측정소명", "측정일시",
            "SO2", "CO", "O3", "NO2", "PM10", "PM25", "주소"]
PARTS = Path("data/raw/parts")
REGIONS = [REGION]
FROM_YEAR = 0


def find_cols(header):
    h = [str(x).strip() if x is not None else "" for x in header]
    idx = {}
    for key in OUT_COLS:
        for i, name in enumerate(h):
            if name == key or name.endswith(f"({key})"):
                idx[key] = i
                break
    miss = [k for k in ["지역", "측정소명", "측정일시", "O3", "NO2", "PM10", "PM25"] if k not in idx]
    if miss:
        raise SystemExit(f"열을 못 찾았습니다: {miss}\n첫 줄: {h}")
    return idx


def extract(src, budget):
    import openpyxl
    t0 = time.time()
    tag = Path(src).stem.split("_")[-1]
    wb = openpyxl.load_workbook(src, read_only=True)
    names = wb.sheetnames
    PARTS.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        dst = PARTS / f"{NAME}_{tag}_{i:02d}.csv"
        if dst.exists():
            continue
        if FROM_YEAR and name.strip()[:4].isdigit() and int(name.strip()[:4]) < FROM_YEAR:
            continue                       # 시트 이름에 연도가 있고 필요 없는 해면 건너뜀
        if budget and time.time() - t0 > budget:
            print(f"{tag}: 시간이 다 돼서 멈춤. 다시 실행하면 이어서 합니다.", flush=True)
            return False
        tmp = dst.with_suffix(".part")
        k = 0
        with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(OUT_COLS)
            rows = wb[name].iter_rows(values_only=True)
            idx = find_cols(next(rows))
            for row in rows:
                region = row[idx["지역"]]
                if region and any(r in str(region) for r in REGIONS):
                    w.writerow([row[idx[c]] if c in idx else "" for c in OUT_COLS])
                    k += 1
        os.replace(tmp, dst)
        print(f"{tag} [{i + 1}/{len(names)}] {name.strip()}  익산 {k:,}행  {time.time() - t0:.0f}초", flush=True)
    print(f"{tag}: 전부 끝남", flush=True)
    return True


def merge():
    import pandas as pd
    files = sorted(glob.glob(str(PARTS / f"{NAME}_*_[0-9][0-9].csv")))
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype=str) for f in files])
    df = df.drop_duplicates(subset=["측정소명", "측정일시"])
    df = df.sort_values(["측정소명", "측정일시"])
    dst = Path(f"data/raw/{NAME}_all.csv")
    df.to_csv(dst, index=False, encoding="utf-8-sig")
    print(f"저장: {dst}  {len(df):,}행  (조각 {len(files)}개)")
    years = df["측정일시"].str[:4]
    print(pd.crosstab(df["측정소명"], years))


ap = argparse.ArgumentParser()
ap.add_argument("src", nargs="?")
ap.add_argument("--budget", type=float, default=0)
ap.add_argument("--merge", action="store_true")
ap.add_argument("--regions", default=None, help="쉼표로 구분한 지역 이름 일부 (기본: 익산)")
ap.add_argument("--name", default="iksan", help="결과 이름 (기본 iksan)")
ap.add_argument("--from-year", type=int, default=0, help="이 해보다 앞선 시트는 건너뜀")
a = ap.parse_args()
NAME = a.name
FROM_YEAR = a.from_year
if a.regions:
    REGIONS = [r.strip() for r in a.regions.split(",")]
if NAME != "iksan":
    PARTS = Path(f"data/raw/parts_{NAME}")
if a.merge:
    merge()
else:
    extract(a.src, a.budget)
