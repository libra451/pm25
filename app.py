# app.py
# 익산시 PM2.5 예측 결과 대시보드 (Streamlit)
#
#   streamlit run app.py
#
# 브라우저가 열리고 localhost:8501 로 화면이 뜬다.
# 이 화면은 학습을 하지 않는다. train.py / arima.py 가 만들어 둔
# results/ 폴더의 결과를 읽어서 보여주기만 한다.

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="익산시 PM2.5 예측", layout="wide")

RESULTS = Path("results")

st.title("익산시 PM2.5 농도 예측")

# train.py 가 --tag 별로 결과를 남긴다. 어느 실행을 볼지 고른다.
runs = sorted(q.stem.replace("metrics_", "") for q in RESULTS.glob("metrics_*.json"))
if not runs:
    st.error(
        "results 폴더에 결과가 없습니다.\n\n"
        "먼저 아래를 실행하세요:\n"
        "1. python prepare.py data/raw/iksan_2024.csv 모현동 --weather <ASOS파일>.csv\n"
        "2. python train.py data/processed/모현동_clean.csv --tag base"
    )
    st.stop()

LABELS = {"base": "대기질만", "wx": "+ 과거 기상", "wxp": "+ 완벽예보 가정",
          "wx_perfect": "+ 완벽예보 가정"}


def nice(tag):
    for k, v in LABELS.items():
        if tag == k:
            return f"{v}  ({tag})"
        if tag.startswith(k + "_s"):
            return f"{v}  씨드 {tag.rsplit('_s', 1)[1]}"
    return tag


default = runs.index("base") if "base" in runs else 0
run = st.selectbox("어느 실행을 볼지", runs, index=default, format_func=nice)

PRED = RESULTS / f"test_predictions_{run}.csv"
METRICS = RESULTS / f"metrics_{run}.json"
if not PRED.exists():
    st.error(f"{PRED} 가 없습니다. train.py 를 --tag {run} 으로 다시 돌리세요.")
    st.stop()

df = pd.read_csv(PRED, parse_dates=["time"], encoding="utf-8-sig")
metrics = json.loads(METRICS.read_text(encoding="utf-8"))
if metrics.get("config"):
    st.caption(f"구성: **{metrics['config']}**  ·  씨드 {metrics.get('seed', '?')}")


# ---------------------------------------------------------------
# ARIMA 가져오기
#   ARIMA 는 난수가 없어서 씨드와 무관하게 같은 값이다.
#   arima.py 를 한 번만 돌렸어도 모든 실행 화면에서 비교할 수 있게
#   다른 결과 파일에서 끌어온다.
# ---------------------------------------------------------------
def borrow_arima(df, metrics, run):
    if "arima_mae" in metrics and "arima" in df.columns:
        return df, metrics, None

    cands = [q for q in RESULTS.glob("metrics_*.json")] + [RESULTS / "metrics.json"]
    for q in cands:
        if not q.exists() or q == METRICS:
            continue
        try:
            m2 = json.loads(q.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "arima_mae" not in m2:
            continue
        if m2.get("horizon") != metrics.get("horizon"):
            continue          # 예측 범위가 다르면 비교 대상이 아니다
        tag2 = q.stem.replace("metrics_", "") if q.name != "metrics.json" else None
        pred2 = (RESULTS / f"test_predictions_{tag2}.csv") if tag2 else (RESULTS / "test_predictions.csv")

        for k in ("arima_mae", "arima_rmse", "arima_order"):
            if k in m2:
                metrics[k] = m2[k]
        if "arima" not in df.columns and pred2.exists():
            try:
                d2 = pd.read_csv(pred2, parse_dates=["time"], encoding="utf-8-sig")
                if "arima" in d2.columns and len(d2) == len(df):
                    df = df.merge(d2[["time", "arima"]], on="time", how="left")
            except Exception:
                pass
        return df, metrics, (tag2 or "metrics.json")
    return df, metrics, None


df, metrics, borrowed = borrow_arima(df, metrics, run)
if borrowed:
    st.caption(f"ARIMA 값은 `{borrowed}` 실행에서 가져왔습니다 "
               "(ARIMA 는 난수가 없어 씨드와 무관하게 같은 값입니다)")
elif "arima_mae" not in metrics:
    st.caption("ARIMA 비교군이 없습니다. "
               "`python arima.py data/processed/모현동_clean.csv` 를 돌리면 함께 표시됩니다.")

H = metrics.get("horizon", 1)
NAIVE = metrics.get("naive_name", f"{H}시간 전 값")
st.caption(f"과거 {metrics.get('seq_len', 48)}시간을 보고 **{H}시간 뒤** 농도를 예측한다")

# 비교할 모델 중 실제로 결과가 있는 것만
MODELS = {
    "실제값": "actual",
    f"기준선 A · {NAIVE}": "persistence",
    "기준선 B · 항상 평균": "meanbase",
    "ARIMA": "arima",
    "LSTM": "lstm",
}
available = {k: v for k, v in MODELS.items() if v in df.columns}

# ---------------------------------------------------------------
# 사이드바 — 데이터 정보와 선택
# ---------------------------------------------------------------
with st.sidebar:
    st.header("데이터")
    st.write(f"**측정소** {metrics.get('station', '-')}")
    st.write(f"**전체 기간** {metrics.get('data_start', '-')[:16]}")
    st.write(f"　　　　～ {metrics.get('data_end', '-')[:16]}")
    st.write(f"**전체** {metrics.get('total_hours', '-')}시간")
    st.caption(
        f"학습 {metrics.get('train_hours', '-')} / "
        f"검증 {metrics.get('val_hours', '-')} / "
        f"테스트 {metrics.get('test_hours', '-')}시간 (시간 순서대로 분할)"
    )

    st.divider()
    st.header("보기 설정")
    picked = st.multiselect(
        "그래프에 표시할 것",
        [k for k in available if k != "실제값"],
        default=[k for k in available if k not in ("실제값",)],
    )

    tmin = df["time"].min().date()
    tmax = df["time"].max().date()
    default_start = max(tmin, tmax - pd.Timedelta(days=13))
    d1, d2 = st.slider(
        "볼 기간",
        min_value=tmin, max_value=tmax,
        value=(default_start, tmax),
        format="MM/DD",
    )
    st.caption("기간을 좁히면 x축이 시각 단위로 바뀝니다")

    st.divider()
    st.caption("출처: 환경부 / 한국환경공단 에어코리아")
    st.caption("실시간 측정자료이므로 기기 점검·통신 장애 등으로 값에 오류가 있을 수 있습니다.")

# ---------------------------------------------------------------
# 성능 지표
# ---------------------------------------------------------------
st.subheader("테스트 구간 성능")

n_eval = metrics.get("test_samples_evaluated")
if n_eval:
    st.caption(
        f"실제 측정값 {n_eval}시간으로 계산했습니다. "
        f"결측이라 직전 값으로 채운 시점은 평가에서 뺐습니다."
    )

rows = []
if "persistence_mae" in metrics:
    rows.append((f"기준선 A · {NAIVE}", metrics["persistence_mae"], metrics["persistence_rmse"]))
if "meanbase_mae" in metrics:
    rows.append((f"기준선 B · 항상 {metrics.get('train_mean', '평균')} 찍기",
                 metrics["meanbase_mae"], metrics["meanbase_rmse"]))
if "arima_mae" in metrics:
    order = metrics.get("arima_order", [])
    name = f"ARIMA{tuple(order)}" if order else "ARIMA"
    rows.append((name, metrics["arima_mae"], metrics["arima_rmse"]))
if "lstm_mae" in metrics:
    rows.append(("LSTM", metrics["lstm_mae"], metrics["lstm_rmse"]))

if rows:
    cols = st.columns(len(rows))
    best_mae = min(r[1] for r in rows)
    for col, (name, mae, rmse) in zip(cols, rows):
        with col:
            st.metric(label=name, value=f"MAE {mae:.2f}")
            mark = "가장 낮음" if mae == best_mae else f"가장 낮은 값보다 +{mae - best_mae:.2f}"
            st.caption(f"RMSE {rmse:.2f} ㎍/㎥ · {mark}")

    st.dataframe(
        pd.DataFrame(rows, columns=["모델", "MAE (㎍/㎥)", "RMSE (㎍/㎥)"]),
        hide_index=True,
        use_container_width=True,
    )

    mb = metrics.get("meanbase_mae")
    if mb is not None:
        worse = [n for n, m, _ in rows if "기준선" not in n and m >= mb]
        if worse:
            st.warning(
                f"**{', '.join(worse)}** 의 MAE가 '항상 평균만 찍기'(기준선 B)보다 높습니다. "
                "입력 자료에 24시간 뒤를 맞힐 정보가 부족하다는 신호입니다.",
            )

# ---------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------
st.subheader("실제값과 예측값")

view = df[(df["time"].dt.date >= d1) & (df["time"].dt.date <= d2)]
span_days = max((d2 - d1).days, 1)

# 기간에 따라 x축 눈금 간격과 표기를 바꾼다
if span_days <= 2:
    tick, fmt = {"interval": "hour", "step": 3}, "%d일 %H시"
elif span_days <= 5:
    tick, fmt = {"interval": "hour", "step": 12}, "%m/%d %H시"
elif span_days <= 16:
    tick, fmt = {"interval": "day", "step": 1}, "%m/%d"
elif span_days <= 40:
    tick, fmt = {"interval": "day", "step": 3}, "%m/%d"
else:
    tick, fmt = {"interval": "week", "step": 1}, "%m/%d"

COLORS = {"실제값": "#adb5bd", "LSTM": "#ff922b", "ARIMA": "#4dabf7",
          "기준선 B · 항상 평균": "#f06595"}
WIDTHS = {"실제값": 2.8}
label_of = {v: k for k, v in available.items()}

plot_cols = ["actual"] + [available[k] for k in picked]
long = (view[["time"] + plot_cols]
        .melt(id_vars="time", var_name="col", value_name="pm25"))
long["모델"] = long["col"].map(label_of)

order = ["실제값"] + [k for k in available if k in picked]
palette = [COLORS.get(k, "#69db7c") for k in order]

chart = (
    alt.Chart(long)
    .mark_line(interpolate="monotone")
    .encode(
        x=alt.X("time:T",
                axis=alt.Axis(format=fmt, tickCount=tick, labelAngle=0,
                              title=None, grid=True, labelOverlap=True),
                scale=alt.Scale(nice=False)),
        y=alt.Y("pm25:Q", title="PM2.5 (㎍/㎥)",
                scale=alt.Scale(zero=False, nice=True)),
        color=alt.Color("모델:N",
                        scale=alt.Scale(domain=order, range=palette),
                        legend=alt.Legend(orient="top", title=None)),
        strokeWidth=alt.StrokeWidth("모델:N",
                                    scale=alt.Scale(domain=order,
                                                    range=[WIDTHS.get(k, 1.6) for k in order]),
                                    legend=None),
        tooltip=[alt.Tooltip("time:T", title="시각", format="%m/%d %H시"),
                 alt.Tooltip("모델:N"),
                 alt.Tooltip("pm25:Q", title="농도", format=".1f")],
    )
    .properties(height=420)
    .interactive(bind_y=False)
)
st.altair_chart(chart, use_container_width=True)
st.caption("가로로 끌면 기간을 옮길 수 있고, 휠을 돌리면 확대·축소됩니다")

if "is_filled" in view.columns and view["is_filled"].sum() > 0:
    st.caption(
        f"이 구간에는 결측을 채운 시점이 {int(view['is_filled'].sum())}시간 포함돼 있습니다. "
        "그 구간은 값이 평평하게 보이며 성능 계산에서는 제외했습니다."
    )

# ---------------------------------------------------------------
# 얼마나 움직이는 예측인가
# ---------------------------------------------------------------
st.subheader("예측이 실제만큼 움직이는가")
st.caption(
    "오차가 작다고 쓸모 있는 예측은 아닙니다. 늘 평균 근처만 찍어도 오차는 작게 나옵니다. "
    "실제값과 비슷한 폭으로 움직이는지, 고농도 시점에 실제로 값을 올리는지 함께 봐야 합니다."
)

eval_df = df[df["is_filled"] == 0] if "is_filled" in df.columns else df
HI = 35  # 이 값 이상을 고농도로 본다
hi = eval_df[eval_df["actual"] >= HI]

move = []
for label, col in available.items():
    v = eval_df[col]
    move.append({
        "모델": label,
        "표준편차": round(float(v.std()), 1),
        "최소": round(float(v.min()), 1),
        "최대": round(float(v.max()), 1),
        f"실제 {HI}↑ 구간 평균 예측": round(float(hi[col].mean()), 1) if len(hi) else None,
    })
st.dataframe(pd.DataFrame(move), hide_index=True, use_container_width=True)
if len(hi):
    st.caption(
        f"실제값이 {HI} ㎍/㎥ 이상이었던 {len(hi)}시간의 평균은 "
        f"{hi['actual'].mean():.1f} ㎍/㎥ 였습니다."
    )

# ---------------------------------------------------------------
# 환경부 등급으로 바꿔서 보기
# ---------------------------------------------------------------
st.subheader("등급으로 보면")
st.caption(
    "환경부 기준(좋음 0~15, 보통 16~35, 나쁨 36~75, 매우나쁨 76~)으로 바꿔서, "
    "예측이 맞는 등급을 집었는지 본다. 실제로 필요한 건 숫자보다 '내일 나쁨인가'다."
)

BINS = [16, 36, 76]
GRADES = ["좋음", "보통", "나쁨", "매우나쁨"]
g_true = np.digitize(eval_df["actual"].values, BINS)
bad_mask = g_true >= 2

dist = {GRADES[i]: int((g_true == i).sum()) for i in range(4)}
st.caption("실제 등급 분포 — " + " · ".join(f"{k} {v}시간" for k, v in dist.items()))

grows = []
for label, col in available.items():
    if col == "actual":
        continue
    g_pred = np.digitize(eval_df[col].values, BINS)
    grows.append({
        "모델": label,
        "등급 적중": f"{(g_true == g_pred).mean() * 100:.1f}%",
        "나쁨 포착": f"{((g_pred >= 2) & bad_mask).sum() / max(bad_mask.sum(), 1) * 100:.1f}%",
        "예측 최대": f"{eval_df[col].max():.1f}",
    })
st.dataframe(pd.DataFrame(grows), hide_index=True, use_container_width=True)
st.caption(
    f"나쁨 포착 = 실제로 나쁨 이상이었던 {int(bad_mask.sum())}시간 중 "
    "나쁨 이상으로 예측한 비율. 예측 최대가 36에 못 미치면 나쁨을 한 번도 부르지 못한다."
)

# ---------------------------------------------------------------
# 오차 크기별 분포
# ---------------------------------------------------------------
st.subheader("예측이 얼마나 빗나갔나")

eval_df = df[df["is_filled"] == 0] if "is_filled" in df.columns else df
bins = [0, 2, 5, 10, np.inf]
labels = ["2 이하", "2~5", "5~10", "10 초과"]

dist = {}
for name, col in available.items():
    if col == "actual":
        continue
    err = (eval_df[col] - eval_df["actual"]).abs()
    counts = pd.cut(err, bins=bins, labels=labels, right=False).value_counts()
    dist[name] = (counts / len(err) * 100).round(1)

if dist:
    st.caption("오차 크기(㎍/㎥)별로 몇 %의 시간이 거기에 들어가는지")
    st.dataframe(
        pd.DataFrame(dist).reindex(labels).rename_axis("오차 범위"),
        use_container_width=True,
    )

# ---------------------------------------------------------------
# 모델 구성
# ---------------------------------------------------------------
with st.expander("모델 구성 보기"):
    st.write(f"**입력** 과거 {metrics.get('seq_len', '-')}시간 × "
             f"{len(metrics.get('features', []))}개 변수 "
             f"({', '.join(metrics.get('features', []))})")
    st.write(f"**출력** {H}시간 뒤의 PM2.5 농도 (㎍/㎥)")
    st.write(f"**누수 방지** t 시점을 맞힐 때 t-{H} 시각까지의 자료만 입력에 넣는다")
    st.write(f"**LSTM** 은닉 {metrics.get('hidden', '-')}차원 1층, "
             f"에폭 {metrics.get('epochs', '-')}, "
             f"검증 MAE가 가장 낮은 시점의 가중치 사용")
    st.write(f"**학습 샘플** {metrics.get('train_samples', '-')}개")
    st.write("**정규화** 평균과 표준편차를 학습 구간에서만 계산해 전 구간에 적용")
    st.write("**결측 처리** 직전 시간 값으로 채움. 채운 시점은 성능 계산에서 제외")

with st.expander("예측값 표로 보기"):
    st.dataframe(view, hide_index=True, use_container_width=True)
