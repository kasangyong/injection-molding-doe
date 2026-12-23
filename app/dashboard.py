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

from doe import config, design, fit, io, optimize, spc  # noqa: E402

# chart tokens (light mode)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
CRITICAL = "#dc3c3d"
DIVERGING = [[0.0, "#1757ac"], [0.5, "#efefef"], [1.0, "#ec4647"]]

T, D = config.TARGET_WEIGHT, config.DELTA
LSL, USL = T - D, T + D
STEP = {"Tinj": 1.0, "tinj": 0.025, "Pinj": 0.5, "Ph": 0.5, "Bp": 0.5, "th": 0.1}
FMT = {"Tinj": "%.0f", "tinj": "%.3f", "Pinj": "%.1f", "Ph": "%.1f", "Bp": "%.1f", "th": "%.1f"}


def label(f: str) -> str:
    return f"{config.LABEL_KO[f]} {f} ({config.UNITS[f]})"


def style(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 60, "r": 20, "t": 56 if title else 24, "b": 50},
        font={"color": INK, "size": 13},
        title={"text": title, "font": {"size": 15}} if title else None,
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


def page_overview() -> None:
    st.title("사출 성형 공정 조건 대시보드")
    st.caption("PP 부품 사출 실험 1,000배치 · 앞 768배치로 모형 적합, 뒤 232배치로 한 번만 검증 · 목표 무게 5.645 g, 공차 ±0.05 g(가정)")
    val = summary("reports/validation_result.json")
    lof = summary("reports/tables/lack_of_fit.json")
    passed = sum(val[k]["verdict"] == "통과" for k in ["V1", "V2", "V3", "V4", "V5"])
    sd_pe = lof["w_mean"]["sd_pure_error"]
    c = st.columns(5)
    c[0].metric("검증 주 판정", f"{passed} / 5 통과")
    c[1].metric("무게 예측 오차 (RMSE)", f"{val['V1']['rmse']:.3f} g", help="검증 177배치, RSM")
    c[2].metric("성형 가능성 판별 (AUC)", f"{val['V2']['auc']:.3f}")
    c[3].metric("같은 조건 배치 간 SD", f"{sd_pe:.3f} g", help="효과 없는 인자(Bp, th)만 다른 배치들로 구한 순수 오차")
    c[4].metric("배치 평균 기준 최대 Cpk", f"{D / (3 * sd_pe):.2f}", help="중심이 정확히 목표일 때. ±0.05 g 공차 가정")

    st.subheader("권장 시작 조건")
    p = start_point()
    st.dataframe(
        pd.DataFrame([{label(f): p[f] for f in config.FACTORS}]), hide_index=True, width="stretch"
    )
    st.markdown(
        "- 시작 후 3배치 평균 무게로 **보압을 재조정**합니다(시작 보정 계산기).\n"
        f"- 검증에서 무게가 예측보다 평균 **{bias():+.3f} g** 무거웠습니다. 그래서 조건을 고정값이 아니라 시작점 + 조정 규칙으로 관리합니다.\n"
        f"- 같은 조건에서도 배치 평균이 {sd_pe:.3f} g만큼 흔들립니다. ±0.05 g 공차라면 조건 최적화만으로는 Cpk 1.33이 안 나옵니다."
    )

    st.subheader("화면 안내")
    st.markdown(
        "| 화면 | 언제 쓰나 |\n|---|---|\n"
        "| 조건 시뮬레이터 | 조건을 바꿨을 때 성형 가능성·무게·에너지가 어떻게 될지 미리 볼 때 |\n"
        "| 운전 창 지도 | 두 인자를 동시에 움직일 때 안전한 영역을 볼 때 |\n"
        "| 요인 효과 | 어떤 인자가 무게를 정하는지 근거(ANOVA)를 볼 때 |\n"
        "| 검증 결과 | 모형을 얼마나 믿을 수 있는지 확인할 때 |\n"
        "| 시작 보정 계산기 | 생산 시작 후 첫 3배치로 보압을 조정할 때 |\n"
        "| I-MR 관리도 | 생산 중 배치 평균 무게를 감시할 때 |"
    )


def page_simulator() -> None:
    st.title("조건 시뮬레이터")
    cond, shift = condition_sidebar()
    _, fitted = require_models()
    natural = pd.DataFrame([cond])
    pred = predict_natural(fitted, natural, shift).iloc[0]
    s_max = fitted.s_max

    pg = float(pred["p_G"])
    status = "✅ 안정" if pg >= 0.9 else ("⚠️ 경계" if pg >= 0.5 else "⛔ 성형 위험")
    w, wg, psd = float(pred["w_mu"]), float(pred["w_mu_gp"]), float(pred["w_psd"])
    inside = bool(optimize.in_window(pred.to_frame().T.astype(float), s_max).iloc[0])
    pconf = float(optimize.p_conform(pred.to_frame().T.astype(float), s_max).iloc[0])

    c = st.columns(4)
    c[0].metric("성형 가능성 P(G)", f"{pg:.3f}", status, delta_color="off")
    c[1].metric("예측 무게 (RSM)", f"{w:.3f} g", f"목표 대비 {w - T:+.3f} g", delta_color="off")
    c[2].metric("예측 무게 (GP, 보조)", f"{wg:.3f} g", f"목표 대비 {wg - T:+.3f} g", delta_color="off")
    c[3].metric("운전 창", "✅ 안" if inside else "❌ 밖", f"공차 안 확률 {pconf:.2f}", delta_color="off",
                help="창 조건: P(G) ≥ 0.9, |예측 무게 − 목표| ≤ 0.05 g, 예측 배치 안 SD ≤ 분석 G 배치 중앙값. "
                + window_check())  # fmt: skip
    c = st.columns(4)
    c[0].metric("95% 예측 구간 (RSM)", f"{w - 1.96 * psd:.3f} ~ {w + 1.96 * psd:.3f} g",
                help="검증에서 실제 포함률은 0.91로, 기준(0.917 이상)에 못 미쳤습니다. 실제 범위는 이보다 넓다고 보세요")
    c[1].metric("배치 안 SD 예측", f"{float(pred['s_pred']):.4f} g", f"기준 {s_max:.4f} g", delta_color="off")
    c[2].metric("에너지 예측", f"{float(pred['e_mu']):.1f} Wh", help="모형 설명력이 낮습니다(R² 18%). 경향만 보세요")
    c[3].metric("사이클 타임", f"{config.CYCLE_CONST + cond['tinj'] + cond['th']:.2f} s", help="15.66 + tinj + th")
    if shift:
        st.info(f"무게 예측에 검증 치우침 +{shift:.3f} g를 더해서 보여 주고 있습니다.")
    else:
        st.caption(
            f"주의: 검증 배치는 이 모형 예측보다 평균 +{bias():.3f} g 무거웠습니다. 운전 창은 성형 가능성은 맞혔지만 "
            "무게 공차는 맞히지 못했습니다. 실제 무게는 시작 보정 계산기로 맞추세요."
        )

    st.subheader("한 인자씩 움직였을 때 (프로파일러)")
    resp = st.radio("반응", ["무게 (g)", "성형 가능성 P(G)", "에너지 (Wh)"], horizontal=True)
    fig = make_subplots(rows=2, cols=3, subplot_titles=[label(f) for f in config.FACTORS],
                        shared_yaxes=True, horizontal_spacing=0.04, vertical_spacing=0.16)  # fmt: skip
    for i, f in enumerate(config.FACTORS):
        lo, hi = config.RANGES[f]
        xs = np.linspace(lo, hi, 41)
        frame = pd.DataFrame([cond] * len(xs))
        frame[f] = xs
        pr = predict_natural(fitted, frame, shift)
        r, col = i // 3 + 1, i % 3 + 1
        series = (
            [("RSM", pr["w_mu"], BLUE), ("GP (보조)", pr["w_mu_gp"], ORANGE)] if resp.startswith("무게")
            else [("P(G)", pr["p_G"], BLUE)] if resp.startswith("성형") else [("에너지", pr["e_mu"], BLUE)]
        )  # fmt: skip
        for name, ys, color in series:
            fig.add_trace(go.Scatter(x=xs, y=ys, name=name, line={"color": color, "width": 2},
                                     legendgroup=name, showlegend=(i == 0 and len(series) > 1),
                                     hovertemplate=f"{f} %{{x:.3g}}<br>{name} %{{y:.3f}}<extra></extra>"),
                          row=r, col=col)  # fmt: skip
        fig.add_vline(x=cond[f], line={"color": INK2, "width": 1, "dash": "dash"}, row=r, col=col)
        if resp.startswith("무게"):
            fig.add_hrect(y0=LSL, y1=USL, fillcolor="#efefef", opacity=0.8, line_width=0, layer="below",
                          row=r, col=col)  # fmt: skip
    style(fig, height=540)
    fig.update_layout(margin={"t": 80}, legend={"y": 1.1})
    st.plotly_chart(fig, width="stretch")
    st.caption("회색 띠는 공차(±0.05 g), 점선은 현재 설정값입니다. 나머지 인자는 왼쪽 설정값에 고정했습니다.")


def page_window() -> None:
    st.title("운전 창 지도")
    cond, shift = condition_sidebar()
    _, fitted = require_models()
    c = st.columns(3)
    fx = c[0].selectbox("가로축", config.FACTORS, index=config.FACTORS.index("Ph"), format_func=label)
    others = [f for f in config.FACTORS if f != fx]
    fy = c[1].selectbox("세로축", others, index=others.index("Tinj"), format_func=label)
    model = c[2].radio("무게 모형", ["RSM", "GP (보조)"], horizontal=True)

    n = 61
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

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=xs, y=ys, z=dev, zmin=-0.15, zmax=0.15, colorscale=DIVERGING, customdata=hover,
        colorbar={"title": {"text": "목표 대비<br>무게 (g)", "font": {"color": INK2}}, "tickfont": {"color": INK2}},
        hovertemplate=f"{fx} %{{x:.3g}}<br>{fy} %{{y:.3g}}<br>무게 %{{customdata[0]:.3f}} g"
        "<br>P(G) %{customdata[1]:.2f}<br>운전 창 %{customdata[2]}<extra></extra>",
    ))  # fmt: skip
    for level, name in [(-D, "−0.05 g"), (D, "+0.05 g")]:
        fig.add_trace(go.Contour(x=xs, y=ys, z=dev, contours={"start": level, "end": level, "size": 1,
                                 "coloring": "none", "showlabels": True, "labelfont": {"color": INK}},
                                 line={"color": INK, "width": 2}, showscale=False, hoverinfo="skip", name=name,
                                 showlegend=False))  # fmt: skip
    fig.add_trace(go.Contour(x=xs, y=ys, z=pg, contours={"start": 0.9, "end": 0.9, "size": 1, "coloring": "none",
                             "showlabels": True, "labelfont": {"color": INK}},
                             line={"color": INK, "width": 2, "dash": "dash"}, showscale=False, hoverinfo="skip",
                             name="P(G) = 0.9", showlegend=True))  # fmt: skip
    fig.add_trace(go.Scatter(x=[cond[fx]], y=[cond[fy]], mode="markers", name="현재 설정",
                             marker={"symbol": "x", "size": 12, "color": INK, "line": {"width": 2, "color": "white"}},
                             hovertemplate="현재 설정<extra></extra>"))  # fmt: skip
    style(fig, height=560)
    fig.update_xaxes(title_text=label(fx))
    fig.update_yaxes(title_text=label(fy))
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"실선은 무게가 공차 경계(목표 ±0.05 g)인 곳, 점선은 P(G) = 0.9인 곳입니다. 회색에 가까울수록 목표에 가깝습니다. "
        f"표시하지 않은 인자는 왼쪽 설정값에 고정했습니다. 이 단면에서 운전 창 안 비율: {win.mean():.0%}"
    )
    st.warning(f"⚠️ {window_check()}. 경계선은 성형 가능성 판단에는 믿을 만하지만, 무게는 시작 보정 계산기로 맞추세요.")


def page_effects() -> None:
    st.title("요인 효과")
    resp = st.radio("반응", list(fit.RESPONSES), format_func=lambda r: fit.RESPONSES[r], horizontal=True)
    anova = table(f"analyze_anova_{resp}.csv").rename(columns={"Unnamed: 0": "항"})
    terms = anova[anova["항"] != "Residual"].sort_values("partial_eta2")
    fig = go.Figure(go.Bar(
        x=terms["partial_eta2"], y=terms["항"], orientation="h", marker={"color": BLUE},
        customdata=np.c_[terms["F"], terms["p_holm"]],
        hovertemplate="%{y}<br>편 η² %{x:.3f}<br>F %{customdata[0]:.1f}<br>p(Holm) %{customdata[1]:.2g}<extra></extra>",
    ))  # fmt: skip
    style(fig, height=max(320, 22 * len(terms)), title="효과 크기 (편 η², 범주형 2차 교호작용 ANOVA)")
    fig.update_xaxes(title_text="편 η²", range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    with st.expander("ANOVA 표 (Type II, 3차 이상 교호작용은 오차에 합침)"):
        show = anova.rename(columns={"sum_sq": "SS", "df": "자유도", "PR(>F)": "p", "partial_eta2": "편 η²",
                                     "p_holm": "p (Holm)"})  # fmt: skip
        st.dataframe(show, hide_index=True, width="stretch")
    with st.expander("축소 반응표면 계수 (코드화 단위, 계층 유지 후진 제거 α = 0.05)"):
        st.dataframe(table(f"analyze_rsm_reduced_{resp}.csv").rename(columns={"Unnamed: 0": "항"}),
                     hide_index=True, width="stretch")  # fmt: skip

    st.subheader("주효과도 (분석 768배치)")
    if not ensure_dataset():
        st.info("주효과도는 원자료(data/raw/Dataset.csv)가 있어야 그립니다.")
        return
    df, _ = require_models()
    what = st.radio("보기", ["G 배치의 반응 평균", "성형 가능(G) 비율"], horizontal=True)
    fig = make_subplots(rows=1, cols=6, shared_yaxes=True, subplot_titles=[f for f in config.FACTORS],
                        horizontal_spacing=0.02)  # fmt: skip
    for i, f in enumerate(config.FACTORS):
        m = fit.g_frame(df, resp).groupby(f)[resp].mean() if what.startswith("G 배치") else df.groupby(f)["is_G"].mean()
        fig.add_trace(go.Scatter(x=m.index.astype(str), y=m.to_numpy(), mode="lines+markers", showlegend=False,
                                 line={"color": BLUE, "width": 2}, marker={"size": 8},
                                 hovertemplate=f"{f} = %{{x}}<br>평균 %{{y:.3f}}<extra></extra>"),
                      row=1, col=i + 1)  # fmt: skip
    style(fig, height=320)
    st.plotly_chart(fig, width="stretch")


def page_validation() -> None:
    st.title("검증 결과")
    val = summary("reports/validation_result.json")
    st.caption(f"판정 기준을 먼저 커밋한 뒤 검증 {val['n_validation']}배치를 한 번만 열어 판정했습니다. 다시 돌리지 않습니다.")
    rows = [
        ("V1", "주", "무게 예측 RMSE (RSM)", f"{val['V1']['rmse']:.3f} g", f"≤ {val['V1']['threshold']:.3f} g"),
        ("V2", "주", "성형 가능성 AUC", f"{val['V2']['auc']:.3f}", f"≥ {val['V2']['threshold']:.2f}"),
        ("V3", "주", "95% 예측 구간 포함률", f"{val['V3']['coverage']:.3f}",
         f"{val['V3']['band'][0]:.3f} ~ {val['V3']['band'][1]:.3f}"),
        ("V4", "주", "운전 창 안 G 비율", f"안 {val['V4']['G_rate_inside']:.0%} / 밖 {val['V4']['G_rate_outside']:.0%}",
         "안이 밖보다 유의하게 높음"),
        ("V5", "주", "에너지 예측 RMSE", f"{val['V5']['rmse']:.2f} Wh", f"≤ {val['V5']['threshold']:.2f} Wh"),
        ("V1g", "보조", "무게 예측 RMSE (GP)", f"{val['V1g']['rmse']:.3f} g", f"≤ {val['V1g']['threshold']:.3f} g"),
        ("V3b", "보조", "90% 구간 포함률", f"{val['V3b']['coverage']:.3f}",
         f"{val['V3b']['band'][0]:.3f} ~ {val['V3b']['band'][1]:.3f}"),
        ("V7", "보조", "운전 창 안 무게 공차 적합률", f"안 {val['V7']['in_spec_inside']:.0%} / 밖 {val['V7']['in_spec_outside']:.0%}",
         "안이 밖보다 유의하게 높음"),
    ]  # fmt: skip
    verdict = {k: val[k]["verdict"] for k, *_ in rows}
    st.dataframe(
        pd.DataFrame([{"판정": ("✅ " if verdict[k] == "통과" else "❌ ") + verdict[k], "번호": k, "구분": g,
                       "항목": item, "결과": res, "기준": crit} for k, g, item, res, crit in rows]),
        hide_index=True, width="stretch",
    )  # fmt: skip

    st.subheader("예측 무게와 실제 무게 (검증 G 배치)")
    pr = table("validate_predictions.csv")
    g = pr[pr["is_G"] == 1]
    fig = go.Figure()
    for inside, name, color in [(False, "운전 창 밖", BLUE), (True, "운전 창 안", ORANGE)]:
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
    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"회색 띠는 공차(목표 ±0.05 g). 점이 대각선 위에 몰려 있습니다: 실제가 예측보다 평균 {val['supp_weight_bias_rsm']:+.3f} g "
        f"무거웠습니다. 운전 창 안 {val['V6']['n_inside']}배치 중 공차 안은 {val['V6']['n_G_and_in_spec']}배치였습니다."
    )


def page_startup() -> None:
    st.title("시작 보정 계산기")
    st.markdown(
        "권장 시작 조건으로 3사이클 버린 뒤 5사이클(부품 10개)짜리 배치를 **3배치** 만들고 배치 평균 무게를 넣으세요. "
        f"3배치 평균이 목표에서 **±{spc.ADJ_THRESHOLD} g**를 넘게 벗어나면 보압으로 보정합니다."
    )
    c = st.columns(4)
    ph = c[0].number_input("현재 보압 Ph (bar)", *config.RANGES["Ph"], value=start_point()["Ph"], step=0.5)
    means = [c[i + 1].number_input(f"{i + 1}번째 배치 평균 (g)", 4.0, 7.0, T, 0.001, format="%.3f") for i in range(3)]
    adj = spc.startup_adjustment(means, ph)

    r = st.columns(3)
    r[0].metric("3배치 평균", f"{adj.mean:.3f} g", f"목표 대비 {adj.d:+.3f} g", delta_color="off")
    r[1].metric("평균의 잡음 SD", f"{adj.noise_sd:.3f} g", help="같은 조건 배치 간 SD 0.033 g / √3")
    r[2].metric("판단", "🔧 보압 조정" if adj.adjust else "✅ 그대로 생산")
    if adj.adjust:
        st.warning(
            f"보압을 **{ph:.1f} → {adj.ph_new:.1f} bar**로 옮기고 다시 3배치를 재세요. "
            f"(기울기 {spc.PH_SLOPE} g/bar 가정, 두 모형 중 기울기가 큰 쪽이라 넘어서지 않는 방향입니다)"
        )
        if adj.clipped:
            st.error(f"제안값이 설계 범위({spc.PH_RANGE[0]:.0f}~{spc.PH_RANGE[1]:.0f} bar) 끝에 걸렸습니다. 보압만으로는 보정할 수 없습니다. 사출 시간이나 온도를 검토하세요.")
    else:
        st.success("이 보압으로 고정하고 생산에 들어가세요. 이후로는 I-MR 관리도로 감시합니다.")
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


def page_spc() -> None:
    st.title("I-MR 관리도 (배치 평균 무게)")
    empty = pd.DataFrame({"배치": pd.Series(dtype=int), "평균 무게(g)": pd.Series(dtype=float), "라벨": pd.Series(dtype=str)})
    if "spc" not in st.session_state:
        st.session_state["spc"] = empty
    c = st.columns([2, 1, 1])
    up = c[0].file_uploader("CSV 올리기 (열: 배치, 평균 무게(g), 라벨)", type="csv")
    if up is not None and st.session_state.get("spc_file") != up.file_id:
        st.session_state["spc_file"] = up.file_id  # read each upload once, so later edits are not overwritten
        loaded = read_upload(up.getvalue())
        if loaded is None:
            st.error("CSV를 읽지 못했습니다. 열 이름이 `배치, 평균 무게(g), 라벨`인지 확인하세요(UTF-8 또는 CP949).")
        else:
            st.session_state["spc"] = loaded
    if c[1].button("모의 데이터 불러오기", width="stretch"):
        st.session_state["spc"] = demo_batches()
    if c[2].button("비우기", width="stretch"):
        st.session_state["spc"] = empty
    c[1].download_button("CSV 양식 받기", empty.to_csv(index=False).encode("utf-8-sig"), "spc_template.csv",
                         width="stretch")  # fmt: skip

    data = st.data_editor(st.session_state["spc"], num_rows="dynamic", width="stretch", hide_index=True,
                          column_config={"라벨": st.column_config.SelectboxColumn(options=["G", "Y", "R"])})  # fmt: skip
    data = data.dropna(subset=["평균 무게(g)"]).reset_index(drop=True)
    if len(data) < 2:
        st.info("배치 평균 무게를 2개 이상 넣거나, 모의 데이터를 불러오세요.")
        return
    simulated = data.equals(demo_batches())
    x = data["평균 무게(g)"].to_numpy(dtype=float)
    batch = data["배치"].to_numpy() if data["배치"].notna().all() else np.arange(1, len(x) + 1)
    lim = spc.imr_limits(x)
    flags = spc.run_tests(x, lim)
    mr = spc.moving_range(x)

    if lim.provisional:
        st.warning(f"배치가 {len(x)}개라 **잠정 한계**(목표 ± 3 × 0.033 g)를 씁니다. {spc.MIN_POINTS}배치가 모이면 데이터로 한계를 다시 정합니다.")
    else:
        st.success(f"처음 {spc.MIN_POINTS}배치의 이동범위로 한계를 정하고 고정했습니다 (σ = MR̄/1.128 = {lim.sigma:.4f} g). 이후 배치는 이 한계로 판정합니다.")

    tag = " · 모의 데이터" if simulated else ""
    bad = flags[["test1", "test2", "test3"]].any(axis=1).to_numpy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=batch, y=x, mode="lines+markers", name="배치 평균", line={"color": BLUE, "width": 2},
                             marker={"size": 8}, hovertemplate="배치 %{x}<br>%{y:.3f} g<extra></extra>"))  # fmt: skip
    fig.add_trace(go.Scatter(x=batch[bad], y=x[bad], mode="markers", name="판정 규칙 위반",
                             marker={"size": 12, "color": CRITICAL, "symbol": "x", "line": {"width": 1, "color": "white"}},
                             hovertemplate="배치 %{x}: 규칙 위반<extra></extra>"))  # fmt: skip
    for y, name, dash in [(lim.ucl, "UCL", "dash"), (lim.center, "CL", "solid"), (lim.lcl, "LCL", "dash")]:
        fig.add_hline(y=y, line={"color": INK, "width": 1, "dash": dash}, annotation_text=f"{name} {y:.3f}",
                      annotation_position="right", annotation_font_color=INK)  # fmt: skip
    for y, name in [(LSL, "LSL"), (USL, "USL")]:
        fig.add_hline(y=y, line={"color": INK2, "width": 1, "dash": "dot"}, annotation_text=f"{name} {y:.3f}",
                      annotation_position="top left", annotation_font_color=INK2)  # fmt: skip
    style(fig, height=380, title=f"개별값(I) 관리도{tag}")
    fig.update_layout(margin={"r": 110})
    fig.update_yaxes(title_text="배치 평균 무게 (g)")
    fig.update_xaxes(title_text="배치")
    st.plotly_chart(fig, width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=batch, y=mr, mode="lines+markers", name="이동범위", line={"color": BLUE, "width": 2},
                             marker={"size": 8}, hovertemplate="배치 %{x}<br>MR %{y:.3f} g<extra></extra>"))  # fmt: skip
    out = flags["mr_out"].to_numpy()
    fig.add_trace(go.Scatter(x=batch[out], y=mr[out], mode="markers", name="MR 한계 초과",
                             marker={"size": 12, "color": CRITICAL, "symbol": "x"}, hoverinfo="skip"))  # fmt: skip
    for y, name in [(lim.mr_ucl, "UCL"), (lim.mr_bar, "MR̄")]:
        fig.add_hline(y=y, line={"color": INK, "width": 1, "dash": "dash" if name == "UCL" else "solid"},
                      annotation_text=f"{name} {y:.3f}", annotation_position="right", annotation_font_color=INK)  # fmt: skip
    style(fig, height=280, title=f"이동범위(MR) 관리도{tag}")
    fig.update_layout(margin={"r": 110})
    fig.update_yaxes(title_text="이동범위 (g)", rangemode="tozero")
    fig.update_xaxes(title_text="배치")
    st.plotly_chart(fig, width="stretch")

    names = {"test1": "1: 3σ 밖", "test2": "2: 중심선 한쪽 9개 연속", "test3": "3: 6개 연속 상승/하강", "mr_out": "MR 한계 초과"}
    hits = [{"배치": batch[i], "위반": "⛔ " + ", ".join(names[k] for k in names if flags.loc[i, k])}
            for i in range(len(x)) if flags.loc[i].any()]  # fmt: skip
    labels = data["라벨"].fillna("G").astype(str)
    hits += [{"배치": batch[i], "위반": f"⚠️ 라벨 {labels[i]}: Pinj·Tinj 설정 확인"} for i in range(len(x)) if labels[i] != "G"]
    c = st.columns([3, 2])
    with c[0]:
        st.subheader("조치가 필요한 배치")
        st.dataframe(pd.DataFrame(hits) if hits else pd.DataFrame({"배치": [], "위반": []}), hide_index=True,
                     width="stretch")  # fmt: skip
        if not hits:
            st.caption("위반 없음")
    with c[1]:
        st.subheader("공정능력 (공차 ±0.05 g 가정)")
        cap = spc.capability(x, lim.sigma if not lim.provisional else float(np.nanmean(mr)) / spc.D2)
        st.metric("Cpk (군내, MR 기준)", "—" if np.isnan(cap["cpk"]) else f"{cap['cpk']:.2f}")
        st.metric("Ppk (전체 SD 기준)", "—" if np.isnan(cap["ppk"]) else f"{cap['ppk']:.2f}")
        st.metric("공차 밖 배치 비율", f"{cap['share_out']:.0%}")
        if len(x) < spc.MIN_POINTS:
            st.caption(f"{len(x)}배치로 계산한 값이라 불확실성이 큽니다. {spc.MIN_POINTS}배치 이상에서 판단하세요.")

    buf = stdio.StringIO()
    out_df = data.assign(이동범위=mr, **{names[k]: flags[k] for k in names})
    out_df.to_csv(buf, index=False)
    st.download_button("판정 결과 CSV 받기", buf.getvalue().encode("utf-8-sig"), "spc_result.csv")


# ---------------------------------------------------------------- app


def main() -> None:
    st.set_page_config(page_title="사출 성형 DOE 대시보드", page_icon="🏭", layout="wide")
    pages = {
        "보고": [
            st.Page(page_overview, title="개요", icon="📋", url_path="overview", default=True),
            st.Page(page_effects, title="요인 효과", icon="📊", url_path="effects"),
            st.Page(page_validation, title="검증 결과", icon="✅", url_path="validation"),
        ],
        "조건 검토": [
            st.Page(page_simulator, title="조건 시뮬레이터", icon="🎛️", url_path="simulator"),
            st.Page(page_window, title="운전 창 지도", icon="🗺️", url_path="window"),
        ],
        "현장 운영": [
            st.Page(page_startup, title="시작 보정 계산기", icon="🔧", url_path="startup"),
            st.Page(page_spc, title="I-MR 관리도", icon="📈", url_path="spc"),
        ],
    }
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
