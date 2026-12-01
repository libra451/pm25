# make_figure.py
# 발표 슬라이드에 넣을 비교 그림 한 장을 만든다.
# 위: 대기질만  /  아래: 기상 + 완벽예보 가정
#
#   python make_figure.py
#   python make_figure.py --top base --bottom wxp_s2 --days 20
#
# train.py 가 남긴 results/test_predictions_<꼬리말>.csv 를 읽는다.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ap = argparse.ArgumentParser()
ap.add_argument("--top", default="base", help="위 칸에 쓸 꼬리말")
ap.add_argument("--bottom", default=None, help="아래 칸에 쓸 꼬리말 (없으면 자동)")
ap.add_argument("--days", type=int, default=0, help="마지막 며칠만 그릴지 (0이면 전체)")
ap.add_argument("--out", default="results/figure_compare.png")
args = ap.parse_args()

R = Path("results")
runs = sorted(q.stem.replace("test_predictions_", "") for q in R.glob("test_predictions_*.csv"))
if not runs:
    raise SystemExit("results 에 test_predictions_*.csv 가 없습니다. train.py 를 먼저 돌리세요.")

bottom = args.bottom
if bottom is None:
    for cand in ["wxp_s2", "wxp_s1", "wxp_s3", "wx_perfect", "wx_s1", "wx"]:
        if cand in runs:
            bottom = cand
            break
for tag in (args.top, bottom):
    if tag not in runs:
        raise SystemExit(f"'{tag}' 결과가 없습니다. 있는 꼬리말: {', '.join(runs)}")

# ---------------------------------------------------------------
# 한글 글꼴. 없으면 영어로 그린다.
# ---------------------------------------------------------------
KO = None
for name in ["Malgun Gothic", "맑은 고딕", "AppleGothic", "NanumGothic",
             "Noto Sans CJK KR", "Noto Sans KR"]:
    try:
        font_manager.findfont(name, fallback_to_default=False)
        KO = name
        break
    except Exception:
        continue
if KO:
    plt.rcParams["font.family"] = KO
    plt.rcParams["axes.unicode_minus"] = False
    T = {"actual": "실제 측정값", "lstm": "LSTM 예측", "base": "24시간 전 값 기준선",
         "y": "PM2.5 (㎍/㎥)", "mae": "MAE"}
    TITLES = {"base": "대기질 자료만", "wx": "+ 과거 기상",
              "wxp": "+ 기상 (완벽 예보 가정)"}
else:
    print("한글 글꼴을 못 찾아 영어로 그립니다.")
    T = {"actual": "Actual", "lstm": "LSTM", "base": "Persistence (-24h)",
         "y": "PM2.5 (ug/m3)", "mae": "MAE"}
    TITLES = {"base": "Air quality only", "wx": "+ past weather",
              "wxp": "+ weather (perfect forecast)"}


def title_for(tag):
    for k in ["wxp", "wx", "base"]:
        if tag.startswith(k):
            return TITLES[k]
    return tag


def load(tag):
    d = pd.read_csv(R / f"test_predictions_{tag}.csv",
                    parse_dates=["time"], encoding="utf-8-sig")
    m = json.loads((R / f"metrics_{tag}.json").read_text(encoding="utf-8"))
    return d, m


dt, mt = load(args.top)
db, mb = load(bottom)

if args.days:
    cut = dt["time"].max() - pd.Timedelta(days=args.days)
    dt = dt[dt["time"] >= cut]
    db = db[db["time"] >= cut]

ymax = max(dt["actual"].max(), db["actual"].max(),
           dt["lstm"].max(), db["lstm"].max()) * 1.08

fig, axes = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True)
for ax, (d, m, tag) in zip(axes, [(dt, mt, args.top), (db, mb, bottom)]):
    ax.plot(d["time"], d["actual"], color="#343a40", linewidth=1.5, label=T["actual"])
    ax.plot(d["time"], d["lstm"], color="#e8590c", linewidth=1.4, label=T["lstm"])
    if "persistence" in d.columns and tag == args.top:
        ax.plot(d["time"], d["persistence"], color="#ced4da", linewidth=1.0,
                label=T["base"], zorder=0)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(T["y"])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=9, framealpha=0.9)
    ax.set_title(f"{title_for(tag)}    {T['mae']} {m['lstm_mae']:.2f}",
                 loc="left", fontsize=13, fontweight="bold")

fig.tight_layout()
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)

print(f"저장: {out.resolve()}")
print(f"  위  {args.top:12s} MAE {mt['lstm_mae']:.2f}  ({mt.get('config')})")
print(f"  아래 {bottom:12s} MAE {mb['lstm_mae']:.2f}  ({mb.get('config')})")
print(f"  구간 {dt['time'].min()} ~ {dt['time'].max()}  ({len(dt):,}시간)")
print("\n이 PNG 를 발표자료 9장 점선 박스 안에 끌어다 놓으세요.")
