"""Shop-floor dashboard for the injection-molding DOE.

Run from the repository root:  streamlit run app/dashboard.py
Model pages need data/raw/Dataset.csv (see README). Report pages read the committed tables only.
"""

from __future__ import annotations

import hashlib
import io as stdio
import json
import sys
import urllib.request
import warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # hosted runs without `pip install -e .`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from scipy import stats  # noqa: E402

from doe import config, design, fit, io, optimize, spc  # noqa: E402

# chart tokens (light mode)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
CRITICAL = "#dc3c3d"
NEUTRAL = "#4d4d4d"  # operator screens: normal data in gray, color only for abnormal (ISA-101 style)
DIVERGING = [[0.0, "#1757ac"], [0.5, "#efefef"], [1.0, "#ec4647"]]

T, D = config.TARGET_WEIGHT, config.DELTA
LSL, USL = T - D, T + D
STEP = {"Tinj": 1.0, "tinj": 0.025, "Pinj": 0.5, "Ph": 0.5, "Bp": 0.5, "th": 0.1}
FMT = {"Tinj": "%.0f", "tinj": "%.3f", "Pinj": "%.1f", "Ph": "%.1f", "Bp": "%.1f", "th": "%.1f"}


# state colors are reserved for state; normal state stays quiet gray with a green mark
STATUS = {
    "ok": ("#ececec", INK, "#0aac23", "✅"),
    "info": ("#ececec", INK, "#9c9c9c", "ℹ️"),
    "warn": ("#fbb315", "#0b0b0b", "#fbb315", "⚠️"),
    "bad": ("#dc3c3d", "#ffffff", "#dc3c3d", "⛔"),
}


def banner(level: str, title: str, detail: str = "", target: Any = None) -> None:
    """Large state line at the top of a screen: icon + words, never color alone."""
    bg, fg, edge, icon = STATUS[level]
    html = (
        f'<div style="background:{bg};color:{fg};border-left:8px solid {edge};padding:12px 18px;'
        f'border-radius:4px;margin:2px 0 14px 0"><div style="font-size:1.3rem;font-weight:700">{icon} {title}</div>'
        + (f'<div style="font-size:0.95rem;margin-top:4px">{detail}</div>' if detail else "")
        + "</div>"
    )
    (target or st).markdown(html, unsafe_allow_html=True)


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def label(f: str) -> str:
    return f"{config.LABEL_KO[f]} {f} ({config.UNITS[f]})"


def chart_head(name: str, finding: str, target: Any = None) -> None:
    """Chart name, then the one-line result: the same layout as the report figures."""
    box = target if target is not None else st.container()
    box.subheader(name)
    box.markdown(f"**결과:** {finding}")


def how_to_read(text: str) -> None:
    with st.expander("이 그래프 읽는 법"):
        st.markdown(text)


def style(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 60, "r": 20, "t": 84 if title else 24, "b": 50},
        font={"color": INK, "size": 13},
        title={"text": title, "font": {"size": 15}, "y": 0.97, "yanchor": "top"} if title else None,
        hoverlabel={"bgcolor": "white", "font": {"color": INK}},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "font": {"color": INK2}},
        plot_bgcolor="white",
    )
    axis = {"gridcolor": GRID, "linecolor": AXIS, "tickfont": {"color": INK2}, "zeroline": False}
    fig.update_xaxes(**axis, title_font={"color": INK2})
    fig.update_yaxes(**axis, title_font={"color": INK2})
    return fig


# ---------------------------------------------------------------- data and models


@st.cache_data
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.TABLES / name)


@st.cache_data
def summary(path: str) -> dict[str, Any]:
    return json.loads((config.ROOT / path).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="모형을 적합하는 중입니다. 처음 한 번만 30초쯤 걸립니다.")
def models() -> tuple[pd.DataFrame, fit.Fitted]:
    df = io.load("analysis")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = fit.fit_gp_weight(df, fit.fit_all(df))
    return df, fitted


DATA_URL = "https://zenodo.org/records/20309380/files/Dataset.csv?download=1"  # CC BY 4.0


def ensure_dataset() -> bool:
    """Fetch the public dataset once if it is missing (hosted deployments), and check its md5."""
    if config.DATASET.exists():
        return True
    try:
        with urllib.request.urlopen(DATA_URL, timeout=30) as resp:
            raw = resp.read()
    except OSError:
        return False
    if hashlib.md5(raw).hexdigest() != config.DATASET_MD5:
        return False
    config.RAW.mkdir(parents=True, exist_ok=True)
    config.DATASET.write_bytes(raw)
    return True


def require_models() -> tuple[pd.DataFrame, fit.Fitted]:
    if not ensure_dataset():
        st.error(
            "원자료를 받지 못했습니다(인터넷 연결 또는 md5 불일치). https://zenodo.org/records/20309380 에서 Dataset.csv를 받아 "
            "`data/raw/Dataset.csv`에 두고 새로고침하세요. 개요·요인 효과 표·검증·보정 계산기·관리도는 원자료 없이도 됩니다."
        )
        st.stop()
    return models()


def window_check() -> str:
    """Validation outcome of the operating window, for captions next to window displays."""
    v6 = summary("reports/validation_result.json")["V6"]
    return (f"검증에서 창 안 {v6['n_inside']}배치는 모두 G였지만, 무게 공차 안은 {v6['n_G_and_in_spec']}배치뿐이었습니다. "
            f"검증 배치는 예측보다 평균 {bias():+.3f} g 무거웠습니다")  # fmt: skip


def bias() -> float:
    return float(summary("reports/validation_result.json")["supp_weight_bias_rsm"])


def start_point() -> dict[str, float]:
    p = summary("reports/tables/improve_summary.json")["consensus_optimum"]
    return {f: round(float(p[f]), 3) for f in config.FACTORS}


def condition() -> dict[str, float]:
    if "cond" not in st.session_state:
        st.session_state["cond"] = start_point()
    cond: dict[str, float] = st.session_state["cond"]
    return cond


def predict_natural(fitted: fit.Fitted, natural: pd.DataFrame, shift: float) -> pd.DataFrame:
    pred = optimize.predict(fitted, design.code(natural[config.FACTORS]))
    pred["w_mu"] += shift
    pred["w_mu_gp"] += shift
    return pred


def condition_sidebar() -> tuple[dict[str, float], float]:
    """Factor settings shared by the model pages; kept in session state across pages."""
    cond = condition()
    st.sidebar.subheader("운전 조건")
    if st.sidebar.button("권장 시작 조건으로", width="stretch"):
        st.session_state["cond"] = start_point()
        for f in config.FACTORS:
            st.session_state.pop(f"in_{f}", None)
        st.rerun()
    for f in config.FACTORS:
        lo, hi = config.RANGES[f]
        cond[f] = st.sidebar.slider(label(f), lo, hi, float(cond[f]), STEP[f], format=FMT[f], key=f"in_{f}")
    st.sidebar.divider()
    st.session_state.setdefault("use_bias", False)
    use_bias = st.sidebar.checkbox(
        f"검증 치우침 +{bias():.3f} g 반영",
        value=st.session_state["use_bias"],
        help="검증 배치가 모형 예측보다 평균 이만큼 무거웠습니다(사후 확인 값). 원인은 회차 이동인지 보간 편향인지 "
        "구분되지 않았습니다. 켜면 무게 예측에 이 값을 더해서 보여 줍니다.",
    )
    st.session_state["use_bias"] = use_bias
    return cond, bias() if use_bias else 0.0


# ---------------------------------------------------------------- pages


VERDICTS = [
    ("V1", "무게 예측 오차", lambda v: f"RMSE {v['rmse']:.3f} g", lambda v: f"≤ {v['threshold']:.3f} g"),
    ("V2", "성형 가능성 판별", lambda v: f"AUC {v['auc']:.3f}", lambda v: f"≥ {v['threshold']:.2f}"),
    ("V3", "95% 예측 구간 포함률", lambda v: f"{v['coverage']:.3f}", lambda v: f"{v['band'][0]:.3f} ~ {v['band'][1]:.3f}"),
    ("V4", "공정 창 안 G 비율", lambda v: f"안 {v['G_rate_inside']:.0%} · 밖 {v['G_rate_outside']:.0%}",
     lambda v: "안 > 밖 (유의)"),
    ("V5", "에너지 예측 오차", lambda v: f"RMSE {v['rmse']:.1f} Wh", lambda v: f"≤ {v['threshold']:.1f} Wh"),
]  # fmt: skip
SECONDARY = [
    ("V1g", "무게 예측 오차 (GP)", lambda v: f"RMSE {v['rmse']:.3f} g", lambda v: f"≤ {v['threshold']:.3f} g"),
    ("V3b", "90% 예측 구간 포함률", lambda v: f"{v['coverage']:.3f}", lambda v: f"{v['band'][0]:.3f} ~ {v['band'][1]:.3f}"),
    ("V4g", "공정 창 안 G 비율 (GP 창)", lambda v: f"안 {v['G_rate_inside']:.0%} · 밖 {v['G_rate_outside']:.0%}",
     lambda v: "안 > 밖 (유의)"),
    ("V7", "공정 창 안 무게 공차 적합", lambda v: f"안 {v['in_spec_inside']:.0%} · 밖 {v['in_spec_outside']:.0%}",
     lambda v: "안 > 밖 (유의)"),
]  # fmt: skip


def verdict_table(spec: list[Any]) -> None:
    val = summary("reports/validation_result.json")
    rows = [{"판정": ("✅ 통과" if val[k]["verdict"] == "통과" else "❌ 실패"), "항목": name, "결과": res(val[k]),
             "기준": crit(val[k]), "번호": k} for k, name, res, crit in spec]  # fmt: skip
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"판정": st.column_config.TextColumn(width="small"),
                                "번호": st.column_config.TextColumn(width="small")})  # fmt: skip


def page_overview() -> None:
    st.title("사출 성형 공정 조건 대시보드")
    st.caption("PP 부품 사출 실험 1,000배치 · 앞 768배치로 모형 적합 · 뒤 232배치로 한 번만 검증 · 목표 5.645 g ± 0.05 g(가정)")
    val = summary("reports/validation_result.json")
    lof = summary("reports/tables/lack_of_fit.json")
    passed = sum(val[k]["verdict"] == "통과" for k, *_ in VERDICTS)
    sd_pe = lof["w_mean"]["sd_pure_error"]
    banner("warn", f"성형 가능성 목표 달성 · 무게 공차 목표 미달 (검증 주 판정 {passed}/5 통과)",
           f"공정 창 안에서 불량 라벨 0건. 무게는 예측보다 평균 {bias():+.3f} g 무거웠고, 같은 조건 배치 평균 SD가 "
           f"{sd_pe:.3f} g라 ±0.05 g 공차에서 Cpk는 최대 {D / (3 * sd_pe):.2f}입니다.")  # fmt: skip

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("검증 주 판정")
        verdict_table(VERDICTS)
    with right:
        st.subheader("권장 시작 조건")
        p = start_point()
        for row in (config.FACTORS[:3], config.FACTORS[3:]):
            cols = st.columns(3)
            for col, f in zip(cols, row, strict=True):
                col.metric(f"{config.LABEL_KO[f]} {f}", f"{p[f]:g} {config.UNITS[f]}")
        st.caption("시작 후 첫 3배치 평균 무게로 보압을 재조정합니다 (작업자 › 시작 보정 계산기).")

    st.subheader("역할별 화면")
    cols = st.columns(3)
    roles = [
        ("관리자", "결과를 보고받을 때", ["개요", "검증 결과", "요인 효과"]),
        ("엔지니어", "조건을 바꾸기 전에", ["조건 시뮬레이터", "공정 창"]),
        ("작업자", "생산 시작과 생산 중", ["시작 보정 계산기", "I-MR 관리도"]),
    ]
    for col, (who, when, pages) in zip(cols, roles, strict=True):
        with col.container(border=True):
            st.markdown(f"**{who}** · {when}")
            st.markdown("\n".join(f"- {pg}" for pg in pages))


def bounds() -> optimize.Bounds:
    return optimize.Bounds(**summary("reports/tables/improve_summary.json")["bounds"])


OPT_ROWS = [  # (column in the prediction or desirability frame, row label, number format)
    ("D", "종합 만족도 D", ".3f"),
    ("p_G", "성형 가능성 P(G)", ".3f"),
    ("w_mu", "무게 (g)", ".3f"),
    ("s_pred", "배치 안 SD (g)", ".4f"),
    ("e_mu", "에너지 (Wh)", ".1f"),
]
D_OF = {"p_G": "d_G", "w_mu": "d_w", "s_pred": "d_s", "e_mu": "d_E"}


def optimizer_plot(fitted: fit.Fitted, cond: dict[str, float], shift: float) -> None:
    """Minitab response-optimizer layout: one row per response (composite D on top), one column per factor."""
    b = bounds()
    cur = predict_natural(fitted, pd.DataFrame([cond]), shift)
    cur = pd.concat([cur, optimize.desirability(cur, b)], axis=1)
    now: dict[str, float] = {str(k): float(v) for k, v in cur.iloc[0].items()}
    fig = make_subplots(rows=len(OPT_ROWS), cols=len(config.FACTORS), shared_xaxes="columns", shared_yaxes="rows",
                        horizontal_spacing=0.022, vertical_spacing=0.025,
                        column_titles=[f"<b>{f}</b> ({config.UNITS[f]})<br>[{cond[f]:g}]" for f in config.FACTORS])  # fmt: skip
    swing: dict[str, float] = {}
    for j, f in enumerate(config.FACTORS):
        xs = np.linspace(*config.RANGES[f], 41)
        frame = pd.DataFrame([cond] * len(xs))
        frame[f] = xs
        pr = predict_natural(fitted, frame, shift)
        pr = pd.concat([pr, optimize.desirability(pr, b)], axis=1)
        swing[f] = float(np.ptp(pr["D"].to_numpy()))
        for i, (key, name, fmt) in enumerate(OPT_ROWS):
            r, c = i + 1, j + 1
            if key == "w_mu":
                fig.add_hrect(y0=LSL, y1=USL, fillcolor="#e9e9e9", line_width=0, layer="below", row=r, col=c)
                fig.add_trace(go.Scatter(x=xs, y=pr["w_mu_gp"], name="무게 GP (보조)", legendgroup="gp",
                                         showlegend=(j == 0), line={"color": ORANGE, "width": 1.5, "dash": "dot"},
                                         hovertemplate=f"{f} %{{x:.3g}}<br>GP %{{y:.3f}} g<extra></extra>"),
                              row=r, col=c)  # fmt: skip
            fig.add_trace(go.Scatter(x=xs, y=pr[key], name=name, showlegend=False,
                                     line={"color": INK if key == "D" else BLUE, "width": 2},
                                     hovertemplate=f"{f} %{{x:.3g}}<br>{name} %{{y:{fmt}}}<extra></extra>"),
                          row=r, col=c)  # fmt: skip
            fig.add_hline(y=float(now[key]), line={"color": INK2, "width": 1, "dash": "dash"}, row=r, col=c)
            fig.add_vline(x=cond[f], line={"color": INK, "width": 1.5}, row=r, col=c)
    for i, (key, name, fmt) in enumerate(OPT_ROWS):
        tail = f"y = {format(float(now[key]), fmt)}" + (f"<br>d = {float(now[D_OF[key]]):.3f}" if key in D_OF else "")
        dom = fig.layout[f"yaxis{i * len(config.FACTORS) + 1}"].domain
        fig.add_annotation(text=f"<b>{name}</b><br>{tail}", xref="paper", yref="paper", x=-0.055,
                           y=(dom[0] + dom[1]) / 2, xanchor="right", yanchor="middle", align="right",
                           showarrow=False, font={"size": 12, "color": INK})  # fmt: skip
    fig.update_yaxes(range=[0, 1.02], row=1)
    fig.update_yaxes(range=[0, 1.02], row=2)
    style(fig, height=900)
    fig.update_layout(margin={"l": 190, "t": 70, "b": 30}, legend={"y": 1.06, "x": 1, "xanchor": "right"})
    fig.update_xaxes(showticklabels=True, row=len(OPT_ROWS), tickfont={"size": 10})
    fig.update_annotations(font={"size": 12, "color": INK})
    big = [f for f in config.FACTORS if swing[f] >= 0.9 * max(swing.values()) and swing[f] > 0.01]
    flat = [f for f in config.FACTORS if swing[f] < 0.1 * max(swing.values())]
    chart_head("반응 최적화 도구 (최적화 도표)",
               f"현재 설정의 종합 만족도 D = {float(now['D']):.3f}. "
               + (f"D를 크게 바꾸는 인자는 {', '.join(big)}" + (f", 거의 바꾸지 않는 인자는 {', '.join(flat)}" if flat else "")
                  if big else "한 인자만 바꿔서는 D가 0에서 벗어나지 않습니다"))  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    how_to_read(
        "- Minitab 반응 최적화 도구의 최적화 도표와 같은 배치입니다. 열은 인자, 행은 반응이고 맨 위 행이 종합 만족도 D입니다.\n"
        "- 검은 세로선이 현재 설정값(열 제목의 [ ] 안 숫자. Minitab은 빨간 선이지만 이 화면은 빨강을 이상 상태에만 씁니다), 회색 가로 점선이 그 설정에서의 예측값입니다. "
        "왼쪽 행 제목의 y는 예측값, d는 그 반응의 만족도(0~1)입니다.\n"
        "- 각 칸은 그 인자만 설계 범위 끝에서 끝까지 움직이고 나머지는 고정한 예측입니다. 곡선이 가파른 인자가 손잡이입니다.\n"
        "- 만족도 기준: P(G)는 0.5→0.95, 무게는 목표에서 ±0.05 g 안(회색 띠), 배치 안 SD와 에너지는 작을수록 좋음. "
        "D는 네 만족도의 기하평균이라 하나라도 0이면 D도 0입니다.\n"
        "- 무게 행의 주황 점선은 GP(보조) 모형입니다. RSM과 크게 다르면 그 구간의 무게 예측은 불확실합니다."
    )


def page_simulator() -> None:
    st.title("조건 시뮬레이터")
    cond, shift = condition_sidebar()
    _, fitted = require_models()
    natural = pd.DataFrame([cond])
    pred = predict_natural(fitted, natural, shift).iloc[0]
    s_max = fitted.s_max

    pg = float(pred["p_G"])
    status = "안정 (≥ 0.9)" if pg >= 0.9 else ("⚠️ 경계" if pg >= 0.5 else "⛔ 성형 위험")
    w, wg, psd = float(pred["w_mu"]), float(pred["w_mu_gp"]), float(pred["w_psd"])
    inside = bool(optimize.in_window(pred.to_frame().T.astype(float), s_max).iloc[0])
    pconf = float(optimize.p_conform(pred.to_frame().T.astype(float), s_max).iloc[0])

    reasons = []
    if pg < 0.9:
        reasons.append(f"P(G) {pg:.2f} < 0.9")
    if abs(w - T) > D:
        reasons.append(f"예측 무게가 목표에서 {w - T:+.3f} g")
    if float(pred["s_pred"]) > s_max:
        reasons.append("배치 안 산포가 기준보다 큼")
    if pg < 0.5:
        banner("bad", "성형 위험 조건", f"P(G) {pg:.2f}. 사출 압력과 온도를 먼저 올리세요.")
    elif not inside:
        banner("warn", "공정 창 밖", " · ".join(reasons))
    else:
        banner("info", "공정 창 안 · 성형 가능성은 검증됨, 무게는 미검증",
               f"P(G) {pg:.2f} · 예측 무게 {w:.3f} g · 공차 안 확률 {pconf:.2f}. 실제 무게는 시작 보정으로 맞춥니다.")  # fmt: skip

    c = st.columns(4)
    c[0].metric("성형 가능성 P(G)", f"{pg:.3f}", status, delta_color="off", delta_arrow="off")
    c[1].metric("예측 무게 (RSM)", f"{w:.3f} g", f"목표 대비 {w - T:+.3f} g", delta_color="off", delta_arrow="off")
    c[2].metric("예측 무게 (GP, 보조)", f"{wg:.3f} g", f"목표 대비 {wg - T:+.3f} g", delta_color="off", delta_arrow="off")
    c[3].metric("공정 창", "안" if inside else "밖", f"공차 안 확률 {pconf:.2f}", delta_color="off", delta_arrow="off",
                help="창 조건: P(G) ≥ 0.9, |예측 무게 − 목표| ≤ 0.05 g, 예측 배치 안 SD ≤ 분석 G 배치 중앙값. "
                + window_check())  # fmt: skip
    c = st.columns(4)
    c[0].metric("95% 예측 구간 (RSM)", f"{w - 1.96 * psd:.3f} ~ {w + 1.96 * psd:.3f} g",
                help="검증에서 실제 포함률은 0.91로, 기준(0.917 이상)에 못 미쳤습니다. 실제 범위는 이보다 넓다고 보세요")
    c[1].metric("배치 안 SD 예측", f"{float(pred['s_pred']):.4f} g", f"기준 {s_max:.4f} g", delta_color="off", delta_arrow="off")
    c[2].metric("에너지 예측", f"{float(pred['e_mu']):.1f} Wh", help="모형 설명력이 낮습니다(R² 18%). 경향만 보세요")
    c[3].metric("사이클 타임", f"{config.CYCLE_CONST + cond['tinj'] + cond['th']:.2f} s", help="15.66 + tinj + th")
    if shift:
        st.info(f"무게 예측에 검증 치우침 +{shift:.3f} g를 더해서 보여 주고 있습니다.")
    else:
        st.caption(
            f"주의: 검증 배치는 이 모형 예측보다 평균 +{bias():.3f} g 무거웠습니다. 공정 창은 성형 가능성은 맞혔지만 "
            "무게 공차는 맞히지 못했습니다. 실제 무게는 시작 보정 계산기로 맞추세요."
        )

    optimizer_plot(fitted, cond, shift)


def page_window() -> None:
    st.title("공정 창 (겹친 등고선도)")
    cond, shift = condition_sidebar()
    _, fitted = require_models()
    c = st.columns(3)
    fx = c[0].selectbox("가로축", config.FACTORS, index=config.FACTORS.index("Ph"), format_func=label)
    others = [f for f in config.FACTORS if f != fx]
    fy = c[1].selectbox("세로축", others, index=others.index("Tinj"), format_func=label)
    model = c[2].radio("무게 모형", ["RSM", "GP (보조)"], horizontal=True)
    view = st.radio("보기", ["겹친 등고선도", "무게 색 지도"], horizontal=True,
                    help="겹친 등고선도는 Minitab 형식(흰 영역 = 공정 창). 무게 색 지도는 목표 대비 무게를 색으로 보여 줍니다.")  # fmt: skip

    n = 101
    xs = np.linspace(*config.RANGES[fx], n)
    ys = np.linspace(*config.RANGES[fy], n)
    gx, gy = np.meshgrid(xs, ys)
    frame = pd.DataFrame([cond] * gx.size)
    frame[fx], frame[fy] = gx.ravel(), gy.ravel()
    pred = predict_natural(fitted, frame, shift)
    if model != "RSM":
        pred = optimize.gp_view(pred)
    dev = (pred["w_mu"] - T).to_numpy().reshape(n, n)
    pg = pred["p_G"].to_numpy().reshape(n, n)
    win = optimize.in_window(pred, fitted.s_max).to_numpy().reshape(n, n)
    hover = np.dstack([pred["w_mu"].to_numpy().reshape(n, n), pg, np.where(win, "안", "밖")])

    sd = pred["s_pred"].to_numpy().reshape(n, n)
    tip = (f"{fx} %{{x:.3g}}<br>{fy} %{{y:.3g}}<br>무게 %{{customdata[0]:.3f}} g"
           "<br>P(G) %{customdata[1]:.2f}<br>공정 창 %{customdata[2]}<extra></extra>")  # fmt: skip

    def line(z: np.ndarray, level: float, name: str, color: str, dash: str, legend: bool) -> go.Contour:
        return go.Contour(x=xs, y=ys, z=z, contours={"start": level, "end": level, "size": 1, "coloring": "none"},
                          line={"color": color, "width": 2.2, "dash": dash}, showscale=False, hoverinfo="skip",
                          name=name, legendgroup=name, showlegend=legend)  # fmt: skip

    fig = go.Figure()
    if view == "겹친 등고선도":
        fig.add_trace(go.Heatmap(x=xs, y=ys, z=win.astype(float), zmin=0, zmax=1, showscale=False, customdata=hover,
                                 colorscale=[[0, "#d9dbde"], [1, "#ffffff"]], hovertemplate=tip))  # fmt: skip
        def crosses(z: np.ndarray, level: float) -> bool:
            return bool(z.min() < level < z.max())

        wt = f"무게 {LSL:.3f} ~ {USL:.3f} g"
        fig.add_trace(line(dev, -D, wt, BLUE, "solid", crosses(dev, -D) or crosses(dev, D)))
        fig.add_trace(line(dev, D, wt, BLUE, "solid", False))
        fig.add_trace(line(pg, 0.9, "P(G) = 0.9", ORANGE, "dash", crosses(pg, 0.9)))
        fig.add_trace(line(sd, fitted.s_max, f"배치 안 SD = {fitted.s_max:.4f} g", INK2, "dot",
                           crosses(sd, fitted.s_max)))  # fmt: skip
    else:
        fig.add_trace(go.Heatmap(
            x=xs, y=ys, z=dev, zmin=-0.15, zmax=0.15, colorscale=DIVERGING, customdata=hover,
            colorbar={"title": {"text": "목표 대비<br>무게 (g)", "font": {"color": INK2}}, "tickfont": {"color": INK2}},
            hovertemplate=tip,
        ))  # fmt: skip
        fig.add_trace(line(dev, -D, "무게 공차 경계", INK, "solid", True))
        fig.add_trace(line(dev, D, "무게 공차 경계", INK, "solid", False))
        fig.add_trace(line(pg, 0.9, "P(G) = 0.9", INK, "dash", True))
    fig.add_trace(go.Scatter(x=[cond[fx]], y=[cond[fy]], mode="markers", name="현재 설정",
                             marker={"symbol": "x", "size": 12, "color": INK, "line": {"width": 2, "color": "white"}},
                             hovertemplate="현재 설정<extra></extra>"))  # fmt: skip
    style(fig, height=560)
    fig.update_xaxes(title_text=label(fx))
    fig.update_yaxes(title_text=label(fy))
    name = "겹친 등고선도" if view == "겹친 등고선도" else "무게 색 지도"
    chart_head(f"{name}: {fx} × {fy}", f"이 단면에서 공정 창 안에 드는 조건은 {win.mean():.0%}입니다")
    st.plotly_chart(fig, width="stretch")
    if view == "겹친 등고선도":
        how_to_read(
            "- Minitab 겹친 등고선도와 같은 형식입니다. 두 인자만 움직이고, 나머지 인자는 왼쪽 설정값에 고정한 예측입니다.\n"
            "- **흰 영역이 공정 창**입니다. 세 조건(P(G) ≥ 0.9, 예측 무게가 공차 안, 예측 배치 안 SD ≤ 상한)을 모두 만족하는 곳이고, 회색은 하나라도 어긋나는 곳입니다.\n"
            "- 선은 각 조건의 경계입니다. 파란 실선 두 개 사이가 무게 공차 안, 주황 파선은 P(G) = 0.9, 회색 점선은 배치 안 SD 상한입니다.\n"
            "- 어떤 선이 보이지 않으면 이 단면 전체가 그 경계의 한쪽에 있다는 뜻입니다.\n"
            "- × 표시가 현재 설정입니다. 칸에 마우스를 올리면 예측 무게, P(G), 공정 창 여부가 나옵니다."
        )
    else:
        how_to_read(
            "- 두 인자만 움직이고, 나머지 인자는 왼쪽 설정값에 고정한 예측 지도입니다.\n"
            "- 색은 목표 대비 예측 무게입니다. 회색에 가까울수록 목표에 가깝고, 파랑·빨강으로 갈수록 가볍거나 무겁습니다.\n"
            "- 실선 두 개 사이가 무게 공차(목표 ±0.05 g) 안입니다. 파선은 P(G) = 0.9 경계입니다.\n"
            "- 배치 안 SD 경계는 이 지도에 그리지 않았습니다. 공정 창 전체는 ‘겹친 등고선도’ 보기에서 확인하세요.\n"
            "- × 표시가 현재 설정입니다."
        )
    banner("info", "무게 경계선은 참고용", f"{window_check()}. 경계선은 성형 가능성 판단에는 믿을 만하지만, 무게는 시작 보정 계산기로 맞추세요.")


def page_effects() -> None:
    st.title("요인 효과")
    resp = st.radio("반응", list(fit.RESPONSES), format_func=lambda r: fit.RESPONSES[r], horizontal=True)
    anova = table(f"analyze_anova_{resp}.csv").rename(columns={"Unnamed: 0": "항"})
    eff = table(f"analyze_rsm_full_effects_{resp}.csv").rename(columns={"Unnamed: 0": "항"}).sort_values("abs_t")
    full = summary("reports/tables/analyze_summary.json")[f"rsm_{resp}"]["full"]
    tcrit = float(stats.t.ppf(0.975, full["n"] - full["terms"] - 1))
    sig = eff["abs_t"] > tcrit
    fig = go.Figure(go.Bar(
        x=eff["abs_t"], y=eff["항"], orientation="h", marker={"color": np.where(sig, BLUE, "#c9c9c9")},
        customdata=np.c_[eff["coef"], eff["p"]],
        hovertemplate="%{y}<br>|t| %{x:.2f}<br>계수 %{customdata[0]:+.4f}<br>p %{customdata[1]:.2g}<extra></extra>",
    ))  # fmt: skip
    fig.add_vline(x=tcrit, line={"color": INK, "width": 1.5, "dash": "dash"}, annotation_text=f"t = {tcrit:.2f}",
                  annotation_position="bottom right", annotation_font_color=INK)  # fmt: skip
    style(fig, height=max(360, 21 * len(eff)))
    fig.update_xaxes(title_text="|표준화 효과| (t 값)")
    top3 = ", ".join(eff["항"].iloc[::-1].head(3))
    chart_head(f"표준화 효과의 파레토 차트: {fit.RESPONSES[resp]}",
               f"가장 큰 효과는 {top3}. 기준선(α = 0.05)을 넘는 항 {int(sig.sum())}/{len(eff)}개")  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    how_to_read(
        "- Minitab 파레토 차트와 같은 형식입니다. 막대 하나가 2차 반응표면 전체 모형(25항, G 배치, 코드화 단위)의 항 하나이고, 길이는 |t| 값입니다.\n"
        f"- 점선은 유의 기준(α = 0.05에서 t = {tcrit:.2f})입니다. 넘는 막대(파랑)는 효과가 있다고 보고, 회색은 효과가 있다고 말할 근거가 없는 항입니다.\n"
        "- `^2`는 곡률(2차) 항, `:`는 두 인자의 교호작용입니다. 막대에 마우스를 올리면 계수와 p가 나옵니다.\n"
        "- 기준선은 다중 비교를 보정하지 않은 α입니다. 아래 ANOVA 표(범주형 모형, Type II)는 Holm 보정 p를 써서 더 엄격하므로, 기준선을 겨우 넘는 항은 표에서 유의하지 않을 수 있습니다."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**ANOVA** · Type II, 3차 이상 교호작용은 오차에 합침")
        body = anova[anova["항"] != "Residual"].sort_values("partial_eta2", ascending=False)
        st.dataframe(
            pd.DataFrame({"유의": np.where(body["p_holm"] < 0.05, "●", ""), "항": body["항"],
                          "편 η²": body["partial_eta2"], "F": body["F"], "자유도": body["df"].astype(int),
                          "p (Holm)": body["p_holm"].map(p_text)}),
            hide_index=True, width="stretch", height=420,
            column_config={"편 η²": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                           "F": st.column_config.NumberColumn(format="%.1f"),
                           "유의": st.column_config.TextColumn(width="small", help="Holm 보정 p < 0.05")},
        )  # fmt: skip
    with right:
        st.markdown("**축소 반응표면 계수** · 코드화 단위(−1 ~ +1), 계층 유지 후진 제거 α = 0.05")
        coef = table(f"analyze_rsm_reduced_{resp}.csv").rename(columns={"Unnamed: 0": "항"})
        coef = coef[coef["항"] != "const"].sort_values("abs_t", ascending=False)
        st.dataframe(
            pd.DataFrame({"항": coef["항"], "계수": coef["coef"], "|t|": coef["abs_t"],
                          "p": coef["p"].map(p_text)}),
            hide_index=True, width="stretch", height=420,
            column_config={"계수": st.column_config.NumberColumn(format="%+.4f"),
                           "|t|": st.column_config.ProgressColumn(format="%.1f", min_value=0,
                                                                  max_value=float(coef["abs_t"].max()))},
        )  # fmt: skip

    if not ensure_dataset():
        st.info("주효과도는 원자료(data/raw/Dataset.csv)가 있어야 그립니다.")
        return
    df, _ = require_models()
    head = st.container()
    what = st.radio("보기", ["G 배치의 반응 평균", "성형 가능(G) 비율"], horizontal=True)
    fig = make_subplots(rows=1, cols=6, shared_yaxes=True, subplot_titles=[f for f in config.FACTORS],
                        horizontal_spacing=0.02)  # fmt: skip
    base = fit.g_frame(df, resp)[resp] if what.startswith("G 배치") else df["is_G"]
    for i in range(len(config.FACTORS)):
        fig.add_hline(y=float(base.mean()), line={"color": INK2, "width": 1, "dash": "dash"}, row=1, col=i + 1)
    for i, f in enumerate(config.FACTORS):
        m = fit.g_frame(df, resp).groupby(f)[resp].mean() if what.startswith("G 배치") else df.groupby(f)["is_G"].mean()
        fig.add_trace(go.Scatter(x=m.index.astype(str), y=m.to_numpy(), mode="lines+markers", showlegend=False,
                                 line={"color": BLUE, "width": 2}, marker={"size": 8},
                                 hovertemplate=f"{f} = %{{x}}<br>평균 %{{y:.3f}}<extra></extra>"),
                      row=1, col=i + 1)  # fmt: skip
    style(fig, height=320)
    rng = {f: float(np.ptp(np.asarray(tr.y, dtype=float))) for f, tr in zip(config.FACTORS, fig.data, strict=True)}
    top = max(rng, key=lambda k: rng[k])
    chart_head(f"주효과도: {fit.RESPONSES[resp] if what.startswith('G 배치') else '성형 가능(G) 비율'}",
               f"수준에 따라 평균이 가장 크게 바뀌는 인자는 {config.LABEL_KO[top]} {top}(최대−최소 {rng[top]:.3g})",
               target=head)  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    how_to_read(
        "- 칸 하나가 인자 하나이고, 점은 그 수준에서의 평균입니다(분석 768배치. 반응 평균은 G 배치만).\n"
        "- 선이 가파를수록 효과가 크고, 평평하면 효과가 없습니다. 휘어 있으면 곡률(2차 효과)이 있습니다.\n"
        "- 회색 가로 점선은 전체 평균입니다(Minitab 주효과도와 같은 형식). 점이 점선에서 멀수록 그 수준의 효과가 큽니다.\n"
        "- 다른 인자를 평균 낸 값이라 교호작용은 보이지 않습니다. 교호작용이 크면 이 그림만으로 조건을 정하면 안 됩니다.\n"
        "- G 배치는 인자 조합이 고르지 않아(Pinj 5 bar에는 G가 없음) 반응 평균에는 다른 인자의 효과가 섞입니다."
    )


def page_validation() -> None:
    st.title("검증 결과")
    val = summary("reports/validation_result.json")
    st.caption(f"판정 기준을 먼저 커밋한 뒤 검증 {val['n_validation']}배치를 한 번만 열어 판정했습니다. 다시 돌리지 않습니다.")
    failed = [(name, res(val[k]), crit(val[k])) for k, name, res, crit in VERDICTS if val[k]["verdict"] != "통과"]
    detail = " · ".join(f"실패: {n} {r} (기준 {c})" for n, r, c in failed)
    banner("warn" if failed else "ok", f"주 판정 {len(VERDICTS) - len(failed)}/{len(VERDICTS)} 통과",
           (detail + f". 검증 배치가 예측보다 평균 {val['supp_weight_bias_rsm']:+.3f} g 무거웠습니다.") if failed else "")  # fmt: skip
    st.markdown("**주 판정** (사전 등록, 결과를 보고 바꾸지 않음)")
    verdict_table(VERDICTS)
    with st.expander("보조 판정"):
        verdict_table(SECONDARY)
    with st.expander("사후 분석: V3가 실패한 원인 (판정은 실패 그대로)"):
        ph = summary("reports/tables/v3_posthoc.json")
        k = {r["k"]: r for r in ph["startup_shift_from_k_batches"]}
        st.dataframe(pd.DataFrame([
            {"계산": "등록한 구간 (판정 대상)", "포함률": f"{ph['coverage_as_registered']:.3f}", "비고": "실패"},
            {"계산": f"평균 치우침 {ph['mean_shift_g']:+.3f} g를 뺀 경우", "포함률": f"{ph['coverage_after_removing_mean_shift_in_sample']:.3f}",
             "비고": "같은 데이터로 추정·채점한 진단용 값"},
            {"계산": "3배치로 치우침 추정 후 나머지에 적용", "포함률": f"{k[3]['median']:.3f}",
             "비고": f"중앙값. 기준 범위 안 {k[3]['share_in_band']:.0%}"},
            {"계산": "10배치로 치우침 추정 후 나머지에 적용", "포함률": f"{k[10]['median']:.3f}",
             "비고": f"중앙값. 기준 범위 안 {k[10]['share_in_band']:.0%}"},
        ]), hide_index=True, width="stretch")  # fmt: skip
        st.caption("구간 폭은 대체로 맞았고 중심이 어긋난 것이 주된 원인으로 보입니다. 판정 뒤 같은 데이터로 한 계산이라 성능 주장에 쓰지 않습니다. "
                   "확인하려면 새 확인 실험이 필요합니다.")  # fmt: skip

    pr = table("validate_predictions.csv")
    g = pr[pr["is_G"] == 1]
    fig = go.Figure()
    for inside, name, color in [(False, "공정 창 밖", BLUE), (True, "공정 창 안", ORANGE)]:
        part = g[g["window"] == inside]
        fig.add_trace(go.Scatter(
            x=part["w_mu"], y=part["w_mean"], mode="markers", name=f"{name} ({len(part)})",
            marker={"color": color, "size": 8, "line": {"color": "white", "width": 1}},
            customdata=part[["batch"]], hovertemplate="배치 %{customdata[0]}<br>예측 %{x:.3f} g<br>실제 %{y:.3f} g<extra></extra>",
        ))  # fmt: skip
    lo, hi = float(min(g["w_mu"].min(), g["w_mean"].min())), float(max(g["w_mu"].max(), g["w_mean"].max()))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="예측 = 실제",
                             line={"color": INK2, "width": 1, "dash": "dash"}, hoverinfo="skip"))  # fmt: skip
    fig.add_hrect(y0=LSL, y1=USL, fillcolor="#efefef", opacity=0.8, line_width=0, layer="below")
    style(fig, height=480)
    fig.update_xaxes(title_text="예측 무게 (g, RSM)")
    fig.update_yaxes(title_text="실제 배치 평균 무게 (g)")
    chart_head("예측 대 실제 무게 산점도: 검증 G 배치",
               f"실제가 예측보다 평균 {val['supp_weight_bias_rsm']:+.3f} g 무거웠습니다. "
               f"공정 창 안 {val['V6']['n_inside']}배치 중 공차 안은 {val['V6']['n_G_and_in_spec']}배치입니다")  # fmt: skip
    st.plotly_chart(fig, width="stretch")
    how_to_read(
        "- 점 하나가 처음 보는 검증 배치 하나입니다. 가로축은 모형 예측, 세로축은 실측입니다.\n"
        "- 점선(예측 = 실제) 위에 있으면 예측이 맞은 것입니다. 점들이 점선을 따라 올라가면 조건의 순위는 맞힌다는 뜻입니다.\n"
        "- 점들이 점선보다 한쪽으로 몰려 있으면 예측이 체계적으로 치우친 것입니다. 이런 치우침에는 시작 보정(첫 3배치 평균으로 보압 조정)을 권고하지만, 효과는 아직 확인 실험으로 검증하지 않았습니다.\n"
        "- 회색 띠는 공차(목표 ±0.05 g)이고, 주황 점이 사전 등록한 공정 창 안의 배치입니다."
    )


def page_startup() -> None:
    st.title("시작 보정 계산기")
    slot = st.container()
    st.markdown(
        "권장 시작 조건으로 3사이클 버린 뒤 5샷(원판 10개)짜리 배치를 **3배치** 만들고 배치 평균 무게를 넣으세요. "
        f"3배치 평균이 목표에서 **±{spc.ADJ_THRESHOLD} g**를 넘게 벗어나면 보압으로 보정합니다."
    )
    c = st.columns(4)
    ph = c[0].number_input("현재 보압 Ph (bar)", *config.RANGES["Ph"], value=start_point()["Ph"], step=0.5)
    raw = [c[i + 1].number_input(f"{i + 1}번째 배치 평균 (g)", 4.0, 7.0, None, 0.001, format="%.3f",
                                 placeholder="측정값 입력") for i in range(3)]  # fmt: skip
    if any(v is None for v in raw):
        banner("info", "측정값 입력 대기", f"시작 조건으로 만든 3배치의 평균 무게를 모두 넣으면 판단이 나옵니다 ({sum(v is not None for v in raw)}/3).",
               target=slot)  # fmt: skip
        return
    means = [float(v) for v in raw if v is not None]
    adj = spc.startup_adjustment(means, ph)

    r = st.columns(3)
    r[0].metric("3배치 평균", f"{adj.mean:.3f} g", f"목표 대비 {adj.d:+.3f} g", delta_color="off", delta_arrow="off")
    r[1].metric("평균의 잡음 SD", f"{adj.noise_sd:.3f} g", help="같은 조건 배치 평균 SD 0.033 g / √3")
    r[2].metric("조정 기준", f"± {spc.ADJ_THRESHOLD} g", "3배치 평균과 목표의 차이", delta_color="off", delta_arrow="off")
    if adj.adjust and adj.clipped:
        banner("bad", f"보압만으로는 보정 불가 (제안 {adj.ph_new:.1f} bar)",
               f"설계 범위({spc.PH_RANGE[0]:.0f}~{spc.PH_RANGE[1]:.0f} bar) 끝입니다. 사출 시간이나 온도를 엔지니어와 검토하세요.",
               target=slot)  # fmt: skip
    elif adj.adjust:
        banner("warn", f"보압 {ph:.1f} → {adj.ph_new:.1f} bar 로 조정 후 3배치 재측정",
               f"3배치 평균이 목표보다 {adj.d:+.3f} g. 기울기 {spc.PH_SLOPE} g/bar 가정(두 모형 중 큰 쪽이라 넘어서지 않는 방향).",
               target=slot)  # fmt: skip
    else:
        banner("ok", f"보압 {ph:.1f} bar 로 고정하고 생산 시작",
               f"3배치 평균이 목표보다 {adj.d:+.3f} g로 기준 안입니다. 이후로는 I-MR 관리도로 감시합니다.", target=slot)
    st.caption(
        f"한계: {spc.ADJ_THRESHOLD} g 이하의 어긋남은 이 절차로 잡지 못합니다. 중심이 목표에 있을 때 잡음 때문에 조정이 일어날 확률은 약 4%입니다. "
        "GP 모형의 기울기(0.009 g/bar)가 맞다면 한 번에 덜 옮겨지므로 2~3회 반복될 수 있습니다."
    )


def demo_batches() -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    w = T + rng.normal(0, spc.PROVISIONAL_SIGMA, 40)
    w[30:] += 0.06  # a shift after the limits are frozen, to show how the tests react
    return pd.DataFrame({"배치": np.arange(1, 41), "평균 무게(g)": np.round(w, 3), "라벨": "G"})


def read_upload(raw: bytes) -> pd.DataFrame | None:
    for enc in ("utf-8-sig", "cp949"):
        try:
            frame = pd.read_csv(stdio.BytesIO(raw), encoding=enc)
        except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if "평균 무게(g)" not in frame.columns:
            return None
        frame["평균 무게(g)"] = pd.to_numeric(frame["평균 무게(g)"], errors="coerce")
        if "배치" not in frame.columns:
            frame.insert(0, "배치", np.arange(1, len(frame) + 1))
        if "라벨" not in frame.columns:
            frame["라벨"] = "G"
        return frame[["배치", "평균 무게(g)", "라벨"]]
    return None


def capability_sixpack(x: np.ndarray, batch: np.ndarray, cap: dict[str, float], tag: str) -> None:
    """The four capability panels of Minitab's Sixpack (I and MR charts are drawn above)."""
    mean, sw, so = cap["mean"], cap["sigma_within"], cap["sigma_overall"]
    fig = make_subplots(rows=2, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["최근 25배치", "공정능력 히스토그램", "정규 확률도", "공정능력 도표"], vertical_spacing=0.22)  # fmt: skip
    tail = slice(max(0, len(x) - 25), len(x))
    fig.add_trace(go.Scatter(x=batch[tail], y=x[tail], mode="markers", marker={"color": NEUTRAL, "size": 7},
                             showlegend=False, hovertemplate="배치 %{x}<br>%{y:.3f} g<extra></extra>"), row=1, col=1)  # fmt: skip
    fig.add_hline(y=float(x[tail].mean()), line={"color": INK2, "width": 1}, row=1, col=1)

    edges = np.histogram_bin_edges(x, bins="sturges")
    width = float(edges[1] - edges[0]) if len(edges) > 1 and edges[1] > edges[0] else 0.005
    fig.add_trace(go.Histogram(x=x, xbins={"start": float(edges[0]), "end": float(edges[-1]) + 1e-9, "size": width},
                               marker={"color": "#c9c9c9", "line": {"color": "white", "width": 1}},
                               showlegend=False, hovertemplate="%{x} g<br>%{y}배치<extra></extra>"), row=1, col=2)  # fmt: skip
    lo, hi = min(LSL, float(x.min())) - 0.02, max(USL, float(x.max())) + 0.02
    grid = np.linspace(lo, hi, 200)
    for s, name, dash in [(sw, "군내", "solid"), (so, "전체", "dash")]:
        if s > 0:
            fig.add_trace(go.Scatter(x=grid, y=len(x) * width * stats.norm.pdf(grid, mean, s), mode="lines",
                                     name=f"{name} 정규곡선", line={"color": INK if name == "군내" else BLUE,
                                                                     "width": 1.8, "dash": dash},
                                     hoverinfo="skip"), row=1, col=2)  # fmt: skip
    for v, name in [(LSL, "LSL"), (T, "목표"), (USL, "USL")]:
        fig.add_vline(x=v, line={"color": INK2, "width": 1, "dash": "dot" if name != "목표" else "solid"}, row=1, col=2)
        fig.add_annotation(text=name, x=v, xref="x2", yref="y2 domain", y=0.97, showarrow=False, xanchor="left",
                           xshift=3, font={"size": 11, "color": INK2})  # fmt: skip

    srt = np.sort(x)
    z = stats.norm.ppf((np.arange(1, len(x) + 1) - 0.3) / (len(x) + 0.4))  # median ranks, as Minitab
    fig.add_trace(go.Scatter(x=srt, y=z, mode="markers", marker={"color": NEUTRAL, "size": 6}, showlegend=False,
                             hovertemplate="%{x:.3f} g<extra></extra>"), row=2, col=1)  # fmt: skip
    if so > 0:
        fig.add_trace(go.Scatter(x=[mean - 3 * so, mean + 3 * so], y=[-3, 3], mode="lines", showlegend=False,
                                 line={"color": BLUE, "width": 1.5}, hoverinfo="skip"), row=2, col=1)  # fmt: skip
    pct = [1, 5, 20, 50, 80, 95, 99]
    fig.update_yaxes(tickvals=stats.norm.ppf(np.array(pct) / 100), ticktext=[f"{p}%" for p in pct], range=[-3, 3],
                     row=2, col=1)  # fmt: skip
    ad_text = ""
    if len(x) >= 8:
        from statsmodels.stats.diagnostic import normal_ad

        ad, ad_p = normal_ad(x)
        ad_text = f"AD = {ad:.2f}, p = {p_text(float(ad_p))}"
        fig.add_annotation(text=ad_text, xref="x3 domain", yref="y3 domain", x=0.02, y=0.98, showarrow=False,
                           font={"size": 11, "color": INK2}, xanchor="left", yanchor="top")  # fmt: skip

    rows = [("규격", LSL, USL, INK2), ("전체", mean - 3 * so, mean + 3 * so, BLUE), ("군내", mean - 3 * sw, mean + 3 * sw, INK)]
    for i, (name, a, b, color) in enumerate(rows):
        fig.add_trace(go.Scatter(x=[a, b], y=[i, i], mode="lines+markers", showlegend=False,
                                 line={"color": color, "width": 3}, marker={"symbol": "line-ns", "size": 14,
                                                                             "line": {"width": 2, "color": color}},
                                 hovertemplate=f"{name} %{{x:.3f}} g<extra></extra>"), row=2, col=2)  # fmt: skip
    fig.update_yaxes(tickvals=[0, 1, 2], ticktext=[r[0] for r in rows], range=[-0.6, 2.6], row=2, col=2)
    fig.update_xaxes(title_text="배치", row=1, col=1)
    fig.update_xaxes(title_text="배치 평균 무게 (g)", row=1, col=2)
    fig.update_xaxes(title_text="배치 평균 무게 (g)", row=2, col=1)
    fig.update_xaxes(title_text="배치 평균 무게 (g)", row=2, col=2)
    style(fig, height=620)
    fig.update_layout(bargap=0.02, legend={"y": 1.08})
    fig.update_annotations(font={"color": INK})

    def fmt(v: float) -> str:
        return "—" if np.isnan(v) else f"{v:.2f}"

    chart_head(f"공정능력 Sixpack (공차 ±0.05 g 가정){tag}",
               f"Cpk {fmt(cap['cpk'])} · Ppk {fmt(cap['ppk'])} · 공차 밖 배치 {cap['share_out']:.0%}")  # fmt: skip
    left, right = st.columns([4, 1])
    left.plotly_chart(fig, width="stretch")
    with right.container(border=True):
        st.metric("Cpk (군내)", fmt(cap["cpk"]))
        st.metric("Ppk (전체)", fmt(cap["ppk"]))
        st.metric("공차 밖 배치", f"{cap['share_out']:.0%}")
        st.caption(f"평균 {mean:.4f} g\n\nσ 군내 {sw:.4f} g\n\nσ 전체 {so:.4f} g\n\nn = {len(x)}")
    if len(x) < spc.MIN_POINTS:
        st.caption(f"{len(x)}배치로 계산한 값이라 불확실성이 큽니다. {spc.MIN_POINTS}배치 이상에서 판단하세요.")
    how_to_read(
        "- Minitab 공정능력 Sixpack의 여섯 칸 중 네 칸입니다(나머지 I·MR 관리도는 위에 있습니다). 공정이 먼저 관리 상태여야 공정능력 수치가 의미가 있습니다.\n"
        "- **최근 25배치**: 최근에 패턴이나 이동이 있는지 봅니다.\n"
        "- **히스토그램**: 막대가 공차(LSL~USL) 안에 들어와야 합니다. 검은 실선은 군내 σ(MR 기준), 파란 파선은 전체 σ로 그린 정규곡선입니다. 두 곡선이 크게 다르면 배치 사이 이동이 있다는 뜻입니다.\n"
        f"- **정규 확률도**: 점이 직선을 따라가면 정규분포 가정이 맞습니다. Anderson-Darling p가 0.05보다 작으면 정규성이 의심됩니다{(' (' + ad_text + ')') if ad_text else ''}.\n"
        "- **공정능력 도표**: 군내·전체 ±3σ 폭이 규격 폭보다 짧고 안쪽에 있어야 합니다. Cpk·Ppk 1.33 이상이 일반적인 기준입니다.\n"
        "- 군내 σ는 입력한 전체 배치의 MR̄/1.128입니다(Minitab Sixpack과 같은 방식). 위 관리도의 한계는 처음 25배치로 고정한 값이라 둘이 다를 수 있습니다."
    )


def page_spc() -> None:
    st.title("I-MR 관리도 (배치 평균 무게)")
    slot = st.container()
    empty = pd.DataFrame({"배치": pd.Series(dtype=int), "평균 무게(g)": pd.Series(dtype=float), "라벨": pd.Series(dtype=str)})
    if "spc" not in st.session_state:
        st.session_state["spc"] = empty
    view = st.container()
    inputs = st.expander("데이터 입력 · CSV 올리기 또는 표에서 직접 편집", expanded=bool(st.session_state["spc"].empty))
    c = inputs.columns([2, 1, 1])
    up = c[0].file_uploader("CSV 올리기 (열: 배치, 평균 무게(g), 라벨)", type="csv")
    if up is not None and st.session_state.get("spc_file") != up.file_id:
        st.session_state["spc_file"] = up.file_id  # read each upload once, so later edits are not overwritten
        loaded = read_upload(up.getvalue())
        if loaded is None:
            inputs.error("CSV를 읽지 못했습니다. 열 이름이 `배치, 평균 무게(g), 라벨`인지 확인하세요(UTF-8 또는 CP949).")
        else:
            st.session_state["spc"] = loaded
    if c[1].button("모의 데이터 불러오기", width="stretch"):
        st.session_state["spc"] = demo_batches()
    if c[2].button("비우기", width="stretch"):
        st.session_state["spc"] = empty
    c[1].download_button("CSV 양식 받기", empty.to_csv(index=False).encode("utf-8-sig"), "spc_template.csv",
                         width="stretch")  # fmt: skip

    data = inputs.data_editor(st.session_state["spc"], num_rows="dynamic", width="stretch", hide_index=True, height=320,
                          column_config={"라벨": st.column_config.SelectboxColumn(options=["G", "Y", "R"])})  # fmt: skip
    data = data.dropna(subset=["평균 무게(g)"]).reset_index(drop=True)
    if len(data) < 2:
        banner("info", "데이터 없음", "아래 ‘데이터 입력’에서 배치 평균 무게를 2개 이상 넣거나, 모의 데이터를 불러오세요.",
               target=slot)  # fmt: skip
        return
    with view:
        simulated = data.equals(demo_batches())
        x = data["평균 무게(g)"].to_numpy(dtype=float)
        batch = data["배치"].to_numpy() if data["배치"].notna().all() else np.arange(1, len(x) + 1)
        lim = spc.imr_limits(x)
        flags = spc.run_tests(x, lim)
        mr = spc.moving_range(x)

        basis = (f"잠정 한계(목표 ± 3 × {spc.PROVISIONAL_SIGMA} g) · {spc.MIN_POINTS}배치가 모이면 데이터로 다시 정함"
                 if lim.provisional else
                 f"처음 {spc.MIN_POINTS}배치로 정한 고정 한계 · σ = MR̄/1.128 = {lim.sigma:.4f} g")  # fmt: skip
        last = len(x) - 1
        labels = data["라벨"].fillna("G").astype(str)
        recent = [i for i in range(max(0, len(x) - 5), len(x)) if flags.loc[i].any() or labels[i] != "G"]
        if flags.loc[last, "test1"]:
            banner("bad", f"조치 필요: 최근 배치 {batch[last]} 관리 한계 밖", f"생산을 멈추고 설정값·원료를 확인하세요. {basis}",
                   target=slot)  # fmt: skip
        elif recent:
            banner("warn", f"확인 필요: 배치 {', '.join(str(batch[i]) for i in recent)}",
                   f"판정 규칙 위반, MR 한계 초과 또는 G가 아닌 라벨. 아래 조치 표를 보세요. {basis}", target=slot)  # fmt: skip
        else:
            banner("ok", "관리 상태", f"최근 5배치에 규칙 위반·MR 초과·비G 라벨 없음. {basis}", target=slot)

        tag = " · 모의 데이터" if simulated else ""
        bad = flags[["test1", "test2", "test3"]].any(axis=1).to_numpy()
        n_mr = int(flags["mr_out"].sum())
        chart_head(f"판정 요약{tag}",
                   f"{len(x)}배치 중 판정 규칙 위반 {int(bad.sum())}배치, MR 한계 초과 {n_mr}배치")  # fmt: skip
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=batch, y=x, mode="lines+markers", name="배치 평균", line={"color": NEUTRAL, "width": 2},
                                 marker={"size": 8}, hovertemplate="배치 %{x}<br>%{y:.3f} g<extra></extra>"))  # fmt: skip
        fig.add_trace(go.Scatter(x=batch[bad], y=x[bad], mode="markers", name="판정 규칙 위반",
                                 marker={"size": 12, "color": CRITICAL, "symbol": "x", "line": {"width": 1, "color": "white"}},
                                 hovertemplate="배치 %{x}: 규칙 위반<extra></extra>"))  # fmt: skip
        for y, name, dash in [(lim.ucl, "UCL", "dash"), (lim.center, "CL", "solid"), (lim.lcl, "LCL", "dash")]:
            fig.add_hline(y=y, line={"color": INK, "width": 1, "dash": dash}, annotation_text=f"{name} {y:.3f}",
                          annotation_position="right", annotation_font_color=INK)  # fmt: skip
        for k in (1, 2):  # zone boundaries (C | B | A), drawn faint so the 3-sigma limits stay the main lines
            fig.add_hrect(y0=lim.center - k * lim.sigma, y1=lim.center + k * lim.sigma, fillcolor="#8a8a8a",
                          opacity=0.07, line_width=0, layer="below")  # fmt: skip
        for y, name in [(LSL, "LSL"), (USL, "USL")]:
            fig.add_hline(y=y, line={"color": INK2, "width": 1, "dash": "dot"}, annotation_text=f"{name} {y:.3f}",
                          annotation_position="top left", annotation_font_color=INK2)  # fmt: skip
        style(fig, height=380, title="개별값(I) 관리도")
        fig.update_layout(margin={"r": 110})
        fig.update_yaxes(title_text="배치 평균 무게 (g)")
        fig.update_xaxes(title_text="배치")
        st.plotly_chart(fig, width="stretch")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=batch, y=mr, mode="lines+markers", name="이동범위", line={"color": NEUTRAL, "width": 2},
                                 marker={"size": 8}, hovertemplate="배치 %{x}<br>MR %{y:.3f} g<extra></extra>"))  # fmt: skip
        out = flags["mr_out"].to_numpy()
        fig.add_trace(go.Scatter(x=batch[out], y=mr[out], mode="markers", name="MR 한계 초과",
                                 marker={"size": 12, "color": CRITICAL, "symbol": "x"}, hoverinfo="skip"))  # fmt: skip
        for y, name in [(lim.mr_ucl, "UCL"), (lim.mr_bar, "MR̄")]:
            fig.add_hline(y=y, line={"color": INK, "width": 1, "dash": "dash" if name == "UCL" else "solid"},
                          annotation_text=f"{name} {y:.3f}", annotation_position="right", annotation_font_color=INK)  # fmt: skip
        style(fig, height=280, title="이동범위(MR) 관리도")
        fig.update_layout(margin={"r": 110})
        fig.update_yaxes(title_text="이동범위 (g)", rangemode="tozero")
        fig.update_xaxes(title_text="배치")
        st.plotly_chart(fig, width="stretch")
        how_to_read(
            "- 위는 I 관리도(배치 평균 무게), 아래는 MR 관리도(이웃한 두 배치의 차이)입니다. 생산 순서대로 입력해야 의미가 있습니다.\n"
            "- 검은 점선(UCL·LCL)이 관리 한계, 회색 점선(LSL·USL)이 공차입니다. 관리 한계는 공정이 평소에 흔들리는 폭이고, 공차는 고객 요구라서 둘은 다릅니다.\n"
            "- I 관리도의 옅은 띠 두 겹은 중심선 ±1σ, ±2σ 구역입니다. 정상이면 점의 약 2/3가 안쪽 띠(±1σ)에 있고, 바깥 띠에 점이 몰리면 산포가 커진 신호입니다.\n"
            "- I 관리도의 빨간 ×는 판정 규칙 위반입니다. 1: 한 점이 3σ 밖, 2: 중심선 한쪽에 9점 연속, 3: 6점 연속 상승 또는 하강(Minitab 판정 규칙 1~3).\n"
            "- MR 관리도의 빨간 ×는 MR 한계 초과, 즉 이웃 배치 사이에 급변이 있었다는 뜻입니다. 조치는 아래 표를 따르세요."
        )

        names = {"test1": "1: 3σ 밖", "test2": "2: 중심선 한쪽 9개 연속", "test3": "3: 6개 연속 상승/하강", "mr_out": "MR 한계 초과"}
        action = {"test1": "즉시 설정값·원료 확인", "test2": "중심 이동: 시작 보정 다시", "test3": "추세: 원인 조사",
                  "mr_out": "급변: 직전 변경 사항 확인"}  # fmt: skip
        hits = []
        for i in range(len(x)):
            ks = [k for k in names if flags.loc[i, k]]
            if ks:
                hits.append({"구분": "⛔ 즉시" if "test1" in ks else "⚠️ 확인", "배치": batch[i],
                             "규칙": ", ".join(names[k] for k in ks), "조치": " · ".join(action[k] for k in ks),
                             "_i": i})  # fmt: skip
        hits += [{"구분": "⚠️ 확인", "배치": batch[i], "규칙": f"라벨 {labels[i]}", "조치": "Pinj·Tinj 설정 확인", "_i": i}
                 for i in range(len(x)) if labels[i] != "G"]  # fmt: skip
        hits = sorted(hits, key=lambda h: (not str(h["구분"]).startswith("⛔"), -int(h["_i"])))
        hits = [{k: v for k, v in h.items() if k != "_i"} for h in hits]
        st.subheader("조치가 필요한 배치")
        st.dataframe(pd.DataFrame(hits) if hits else pd.DataFrame({"구분": [], "배치": [], "규칙": [], "조치": []}),
                     hide_index=True, width="stretch")  # fmt: skip
        if not hits:
            st.caption("위반 없음")

        cap = spc.capability(x, float(np.nanmean(mr)) / spc.D2)  # Minitab Sixpack: within sigma from all points
        capability_sixpack(x, batch, cap, tag)

        buf = stdio.StringIO()
        out_df = data.assign(이동범위=mr, **{names[k]: flags[k] for k in names})
        out_df.to_csv(buf, index=False)
        st.download_button("판정 결과 CSV 받기", buf.getvalue().encode("utf-8-sig"), "spc_result.csv")


# ---------------------------------------------------------------- app


def main() -> None:
    st.set_page_config(page_title="사출 성형 DOE 대시보드", page_icon="🏭", layout="wide")
    pages = {
        "관리자 · 결과 보고": [
            st.Page(page_overview, title="개요", icon="📋", url_path="overview", default=True),
            st.Page(page_effects, title="요인 효과", icon="📊", url_path="effects"),
            st.Page(page_validation, title="검증 결과", icon="✅", url_path="validation"),
        ],
        "엔지니어 · 조건 검토": [
            st.Page(page_simulator, title="조건 시뮬레이터", icon="🎛️", url_path="simulator"),
            st.Page(page_window, title="공정 창", icon="🗺️", url_path="window"),
        ],
        "작업자 · 현장 운영": [
            st.Page(page_startup, title="시작 보정 계산기", icon="🔧", url_path="startup"),
            st.Page(page_spc, title="I-MR 관리도", icon="📈", url_path="spc"),
        ],
    }
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
