# extract_iksan.py
# 한국환경공단 최종확정 측정자료(전국, 월별 12시트) 엑셀에서
# 익산시 측정소 자료만 뽑아 CSV로 저장한다.
#
#   python extract_iksan.py "한국환경공단_에어코리아_최종확정_측정자료_20241231.xlsx"
#
# 원본은 400MB에 580만 행이라 한 번에 메모리로 올리지 않고
# 한 줄씩 읽어 익산 것만 걸러낸다. 10분 정도 걸린다.

import sys
import csv
import time
from pathlib import Path

import openpyxl

if len(sys.argv) < 2:
    sys.exit('사용법: python extract_iksan.py "<엑셀파일>.xlsx"')

src = Path(sys.argv[1])
if not src.exists():
    sys.exit(f"파일이 없습니다: {src}")

REGION = "익산"           # 걸러낼 지역
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)
dst = OUT / "iksan_2024.csv"

COLS = ["지역", "망", "측정소코드", "측정소명", "측정일시",
        "SO2", "CO", "O3", "NO2", "PM10", "PM25", "주소"]

print(f"원본: {src}  ({src.stat().st_size / 1024 / 1024:.0f} MB)")
t0 = time.time()

wb = openpyxl.load_workbook(src, read_only=True)
print(f"시트 {len(wb.sheetnames)}개\n")

total_scanned = 0
kept = 0
stations = {}

with open(dst, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(COLS)

    for name in wb.sheetnames:
        ws = wb[name]
        n_sheet = 0
        k_sheet = 0
        for row in ws.iter_rows(min_row=2, values_only=True):
            n_sheet += 1
            region = row[0]
            if region and REGION in str(region):
                w.writerow(row)
                k_sheet += 1
                st = row[3]
                stations[st] = stations.get(st, 0) + 1
        total_scanned += n_sheet
        kept += k_sheet
        print(f"  {name.strip():12s} {n_sheet:>8,}행 중 {k_sheet:>6,}행  "
              f"(누적 {kept:,}) {time.time() - t0:.0f}초")

print(f"\n전체 {total_scanned:,}행에서 익산 {kept:,}행 추출")
print(f"저장: {dst.resolve()}")
print(f"걸린 시간: {time.time() - t0:.0f}초\n")

print("측정소별 행 수")
for st, c in sorted(stations.items(), key=lambda x: -x[1]):
    print(f"  {st:10s} {c:>6,}행")
