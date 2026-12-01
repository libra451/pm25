# run_all.py
# 세 가지 구성을 씨드를 바꿔가며 돌리고, 결과를 한 표로 정리한다.
#
#   python run_all.py                     -> 씨드 1,2,3 으로 9번
#   python run_all.py --seeds 1 2 3 4 5   -> 씨드 5개로 15번
#   python run_all.py --only wx wxp       -> 일부 구성만
#
# prepare.py 를 --weather 까지 붙여 먼저 돌려 두어야 한다.
# 한 번에 2~3분씩 걸리므로 9번이면 20~30분 걸린다.

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# 윈도우에서 출력을 받아갈 때 한글 인코딩(cp949)으로 떨어지면
# 일부 기호에서 터진다. 하위 프로세스에 UTF-8을 쓰게 한다.
CHILD_ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

BASE_CSV = "data/processed/모현동_clean.csv"
WX_CSV = "data/processed/모현동_clean_wx.csv"

CONFIGS = {
    "base": ("대기질만", BASE_CSV, []),
    "wx":   ("+ 과거 기상", WX_CSV, ["--weather"]),
    "wxp":  ("+ 완벽예보 가정", WX_CSV, ["--weather", "--perfect-forecast"]),
}

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--only", nargs="+", default=list(CONFIGS),
                choices=list(CONFIGS))
ap.add_argument("--horizon", type=int, default=24)
args = ap.parse_args()

for key in args.only:
    csv = CONFIGS[key][1]
    if not Path(csv).exists():
        sys.exit(f"{csv} 가 없습니다. prepare.py 를 먼저 돌리세요.\n"
                 "  python prepare.py data/raw/iksan_2024.csv 모현동 "
                 "--weather <ASOS파일>.csv")

Path("results").mkdir(exist_ok=True)
total = len(args.only) * len(args.seeds)
print(f"총 {total}회 실행 (구성 {len(args.only)} × 씨드 {len(args.seeds)})\n")

t0 = time.time()
done = 0
for key in args.only:
    label, csv, flags = CONFIGS[key]
    for seed in args.seeds:
        tag = f"{key}_s{seed}"
        done += 1
        print(f"[{done}/{total}] {label}  씨드 {seed} ... ", end="", flush=True)
        cmd = [sys.executable, "train.py", csv,
               "--horizon", str(args.horizon),
               "--seed", str(seed), "--tag", tag] + flags
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=CHILD_ENV)
        if r.returncode != 0:
            print("실패\n")
            print(r.stdout[-1500:])
            print(r.stderr[-1500:])
            if "ModuleNotFoundError" in (r.stderr or ""):
                mod = r.stderr.rsplit("No module named ", 1)[-1].strip().strip("'\"")
                print(f"\n'{mod}' 패키지가 없습니다. 아래를 먼저 실행하세요:")
                print(f"    pip install {mod}")
            sys.exit(f"\n'{' '.join(cmd)}' 가 실패했습니다.")
        m = json.loads(Path(f"results/metrics_{tag}.json").read_text(encoding="utf-8"))
        print(f"MAE {m['lstm_mae']:.2f}   ({time.time() - t0:.0f}초 경과)")

# ---------------------------------------------------------------
# 결과 모으기
# ---------------------------------------------------------------
print("\n" + "=" * 62)
first = json.loads(
    Path(f"results/metrics_{args.only[0]}_s{args.seeds[0]}.json").read_text(encoding="utf-8"))
nb_mae = first["persistence_mae"]
mb_mae = first["meanbase_mae"]
nb_name = first.get("naive_name", "24시간 전 값")

print(f"기준선 A ({nb_name})   MAE {nb_mae:.2f}")
print(f"기준선 B (항상 평균)            MAE {mb_mae:.2f}")
print()
print(f"{'구성':18s}{'MAE평균':>9}{'최소':>8}{'최대':>8}{'표준편차':>9}{'기준선B 대비':>13}{'이긴횟수':>10}")
print("-" * 76)

rows = []
for key in args.only:
    label = CONFIGS[key][0]
    maes, accs, recs = [], [], []
    for seed in args.seeds:
        m = json.loads(
            Path(f"results/metrics_{key}_s{seed}.json").read_text(encoding="utf-8"))
        maes.append(m["lstm_mae"])
        g = m.get("grade_stats", {}).get("LSTM", {})
        if g:
            accs.append(g["grade_acc"])
            recs.append(g["bad_recall"])
    v = np.array(maes)
    win = int((v < mb_mae).sum())
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    print(f"{label:18s}{v.mean():9.2f}{v.min():8.2f}{v.max():8.2f}{sd:9.2f}"
          f"{(mb_mae - v.mean()) / mb_mae * 100:+12.1f}%{win:>6}/{len(v)}")
    rows.append((label, v, accs, recs))

if any(r[2] for r in rows):
    print()
    print(f"{'구성':18s}{'등급적중 평균':>14}{'나쁨포착 평균':>14}")
    print("-" * 46)
    for label, _, accs, recs in rows:
        if accs:
            print(f"{label:18s}{np.mean(accs):13.1f}%{np.mean(recs):13.1f}%")

print()
print("실행마다 값이 흔들립니다. 발표에는 한 번 값이 아니라 위 평균을 쓰세요.")
print(f"걸린 시간 {time.time() - t0:.0f}초")
