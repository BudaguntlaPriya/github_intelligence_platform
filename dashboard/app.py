from __future__ import annotations

import importlib
import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


_NUMPY_ARRAY = np.array


def _safe_numpy_array(*args: Any, **kwargs: Any) -> np.ndarray:
    if kwargs.get("copy") is None or kwargs.get("copy") is False:
        kwargs.pop("copy", None)
    return _NUMPY_ARRAY(*args, **kwargs)


ROOT = Path(__file__).resolve().parents[1]
PRIORITIES = ["Low", "Medium", "High", "Critical"]
logger = logging.getLogger(__name__)
PRIORITY_COLORS = {
    "Low": "#168568",
    "Medium": "#a96c12",
    "High": "#c65b25",
    "Critical": "#c44358",
}
CATEGORY_COLORS = {
    "Bug": "#c44358",
    "Feature": "#5268c9",
    "Documentation": "#7658ad",
    "Security": "#a93755",
    "Performance": "#ad6c1a",
    "Question": "#287b91",
}

st.set_page_config(
    page_title="GitHub Issue Intelligence",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def read_csv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


@st.cache_data(show_spinner=False)
def load_project_data() -> dict[str, pd.DataFrame]:
    files = {
        "issues": ROOT / "cleaned_issues.csv",
        "classified": ROOT / "classification" / "results" / "classified_issues.csv",
        "priorities": ROOT / "summarization" / "results" / "issue_priorities.csv",
        "comments": ROOT / "raw_comments.csv",
    }
    return {name: read_csv(str(path)) for name, path in files.items()}


def _key(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def _series_or(frame: pd.DataFrame, column: str, default: Any = "") -> pd.Series:
    if column in frame.columns:
        return frame[column]
    return pd.Series([default] * len(frame), index=frame.index)


def merged_issues() -> pd.DataFrame:
    data = load_project_data()
    issues = data["issues"].copy()
    if issues.empty:
        return issues

    if "issue_id" not in issues.columns:
        issues["issue_id"] = issues.index.astype(str)
    issues["_key"] = issues["issue_id"].map(_key)

    for name, column in (("classified", "category"), ("priorities", "predicted_priority")):
        extra = data[name]
        if not extra.empty and "issue_id" in extra.columns:
            take = ["issue_id"]
            if column in extra.columns:
                take.append(column)
            extra = extra[take].copy()
            extra["_key"] = extra["issue_id"].map(_key)
            extra = extra.drop_duplicates("_key", keep="last").drop(columns=["issue_id"])
            issues = issues.merge(extra, on="_key", how="left", suffixes=("", f"_{name}"))

    if "category" not in issues.columns:
        issues["category"] = ""
    if "predicted_priority" not in issues.columns:
        issues["predicted_priority"] = ""

    # Prefer the source's existing category and only fill missing values from the classifier export.
    classified = data["classified"]
    if not classified.empty and "category_classified" in issues.columns:
        issues["category"] = issues["category"].replace("", pd.NA).fillna(issues["category_classified"])

    if "created_at" in issues.columns:
        issues["created_at"] = pd.to_datetime(issues["created_at"], errors="coerce", utc=True)
        issues["year"] = issues["created_at"].dt.year.astype("Int64")
    else:
        issues["year"] = pd.Series(pd.NA, index=issues.index, dtype="Int64")
    issues["issue_number"] = pd.to_numeric(_series_or(issues, "issue_number"), errors="coerce").astype("Int64")
    issues["comments"] = pd.to_numeric(_series_or(issues, "comments", 0), errors="coerce").fillna(0)
    issues["title"] = _series_or(issues, "title").fillna("").astype(str)
    if "description" in issues.columns:
        description = issues["description"]
    elif "body" in issues.columns:
        description = issues["body"]
    else:
        description = pd.Series([""] * len(issues), index=issues.index)
    issues["description"] = description.fillna("").astype(str)
    issues["labels"] = _series_or(issues, "labels").fillna("").astype(str)
    issues["category"] = _series_or(issues, "category").fillna("").astype(str)
    issues["predicted_priority"] = _series_or(issues, "predicted_priority").fillna("").astype(str)
    issues["score"] = pd.to_numeric(_series_or(issues, "score"), errors="coerce")
    issues["reasons"] = _series_or(issues, "reasons").fillna("").astype(str)
    return issues


@st.cache_data(show_spinner=False)
def comments_by_issue() -> dict[str, list[str]]:
    comments = load_project_data()["comments"]
    if comments.empty or not {"issue_id", "comment_body"}.issubset(comments.columns):
        return {}
    comments = comments.copy()
    comments["_key"] = comments["issue_id"].map(_key)
    if "created_at" in comments.columns:
        comments["created_at"] = pd.to_datetime(comments["created_at"], errors="coerce", utc=True)
        comments = comments.sort_values("created_at", na_position="last")
    comments["comment_body"] = comments["comment_body"].fillna("").astype(str)
    return {
        issue_id: [body for body in group["comment_body"].tolist() if body.strip()]
        for issue_id, group in comments.groupby("_key", sort=False)
    }


@st.cache_data(show_spinner=False)
def evaluation_text() -> tuple[str, str]:
    priority_path = ROOT / "summarization" / "results" / "priority_evaluation.txt"
    classification_path = ROOT / "classification" / "results" / "classification_report.txt"
    priority = priority_path.read_text(encoding="utf-8") if priority_path.is_file() else ""
    classification = classification_path.read_text(encoding="utf-8") if classification_path.is_file() else ""
    return priority, classification


@st.cache_resource(show_spinner="Loading trained models...")
def load_analyzer() -> Any:
    """Load project models once and pass cached bundles to the existing analyzer."""
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    np.array = _safe_numpy_array
    analyzer_module = importlib.import_module("summarization.analyze_issue")
    priority_module = importlib.import_module("summarization.priority_prediction")
    classification_module = importlib.import_module("classification.issue_classification")

    # Existing analyzer imports patch np.array(copy=None) for old pickles. Keep
    # that compatibility fix without NumPy 2's copy=False exception.
    np.array = _safe_numpy_array
    priority_bundle = priority_module.load_priority_bundle()
    classification_bundle = classification_module.load_bundle()
    original_predict = analyzer_module.predict_priority
    original_classify = analyzer_module._classify_issue_fn
    last_prediction: ContextVar[dict[str, Any] | None] = ContextVar("dashboard_priority_prediction", default=None)

    def cached_predict(*args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["bundle"] = priority_bundle
        prediction = original_predict(*args, **kwargs)
        last_prediction.set(prediction)
        return prediction

    def cached_classify(title: str, description: str = "") -> Any:
        if original_classify is None:
            return None
        return original_classify(title, description, bundle=classification_bundle)

    analyzer_module.predict_priority = cached_predict
    if original_classify is not None:
        analyzer_module._classify_issue_fn = cached_classify

    def analyze_with_probabilities(**kwargs: Any) -> dict[str, Any]:
        last_prediction.set(None)
        result = analyzer_module.analyze_issue(**kwargs)
        prediction = last_prediction.get()
        if prediction:
            result["priority_probabilities"] = prediction.get("probabilities", {})
        return result

    return analyze_with_probabilities


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --ink:#18243b; --muted:#687890; --line:#e4e9f2; --surface:#fff; --wash:#f4f6fb; --blue:#596fe0; --navy:#121d34; --teal:#31c4aa; }
        html, body, [class*="css"] { font-family:'Segoe UI',Inter,Arial,sans-serif; color:var(--ink); }
        [data-testid="stAppViewContainer"] { background:linear-gradient(180deg,#f7f8fc 0%,#f1f4fa 100%); color:var(--ink); color-scheme:light; }
        [data-testid="stHeader"] { background:rgba(247,248,252,.82); }
        [data-testid="stSidebar"] { background:linear-gradient(180deg,#111a2e 0%,#192744 100%); border-right:0; }
        [data-testid="stSidebar"] > div:first-child { padding-top:1.2rem; }
        [data-testid="stSidebar"] h2 { color:#f4f7ff; letter-spacing:-.04em; }
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] label { color:#b8c5dd; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#9eacc5; }
        [data-testid="stSidebar"] [role="radiogroup"] label { border-radius:10px; padding:7px 10px; transition:background .16s ease,color .16s ease; }
        [data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#ffffff10; color:#fff; }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#ffffff15; box-shadow:inset 3px 0 var(--teal); color:#fff; }
        h1,h2,h3 { font-family:'Segoe UI',Inter,Arial,sans-serif; letter-spacing:-.035em; color:var(--ink); }
        h1 { font-weight:800; }
        .hero { position:relative; overflow:hidden; border:1px solid #263755; border-radius:20px; padding:26px 30px; margin:4px 0 24px;
                background:radial-gradient(ellipse at 92% 10%,#344b77 0,transparent 34%),linear-gradient(118deg,#111a2e 0%,#1d2b49 70%,#273858 100%);
                box-shadow:0 14px 32px rgba(20,34,60,.16); }
        .hero:after { content:""; position:absolute; width:190px; height:190px; right:7%; top:-148px; border:1px solid #ffffff20; border-radius:50%; box-shadow:0 0 0 22px #ffffff08,0 0 0 46px #ffffff06; }
        .hero-kicker { color:#72d9c4; font-size:.75rem; font-weight:700; letter-spacing:.15em; text-transform:uppercase; }
        .hero-title { position:relative; z-index:1; font-family:'Segoe UI',Inter,Arial,sans-serif; font-size:clamp(1.7rem,3vw,2.35rem); line-height:1.15; font-weight:800; margin:8px 0 5px; color:#f6f8ff; }
        .hero-sub { position:relative; z-index:1; color:#bdc9dc; font-size:.98rem; margin:0; }
        .card { background:var(--surface); border:1px solid var(--line); border-radius:15px; padding:18px 20px; margin-bottom:14px; box-shadow:0 7px 20px rgba(24,43,78,.045); }
        .kpi { position:relative; overflow:hidden; background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 17px; min-height:102px; box-shadow:0 6px 18px rgba(24,43,78,.045); }
        .kpi:before { content:""; position:absolute; left:0; top:14px; bottom:14px; width:3px; border-radius:0 3px 3px 0; background:linear-gradient(180deg,var(--blue),var(--teal)); }
        .kpi-label { color:#65748c; font-size:.8rem; font-weight:600; }
        .kpi-value { color:#18243b; font:800 1.6rem 'Segoe UI',Arial,sans-serif; margin-top:7px; }
        .kpi-note { color:#8793a6; font-size:.74rem; margin-top:2px; }
        .badge { display:inline-block; border-radius:999px; padding:5px 11px; font-size:.76rem; font-weight:700; border:1px solid transparent; letter-spacing:.01em; }
        .small-note { color:#718097; font-size:.82rem; line-height:1.55; }
        .section-label { color:#687994; font-size:.71rem; text-transform:uppercase; letter-spacing:.12em; font-weight:700; margin-bottom:8px; }
        .reason-item { background:#f7f9fd; border:1px solid #e7ecf4; border-radius:10px; padding:10px 12px; margin:7px 0; color:#35445d; font-size:.88rem; }
        .footer { color:#8793a6; font-size:.74rem; border-top:1px solid #e1e7f0; padding-top:14px; margin-top:26px; }
        div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:14px; border-radius:13px; box-shadow:0 5px 15px rgba(24,43,78,.035); }
        div[data-testid="stMetricLabel"] { color:#687994; }
        div[data-testid="stMetricValue"] { color:#18243b; }
        [data-testid="stWidgetLabel"] p { color:#35445d !important; font-weight:600; }
        [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea { background:#fff !important; color:#18243b !important; -webkit-text-fill-color:#18243b !important; border-radius:10px; }
        [data-testid="stTextInput"] input::placeholder, [data-testid="stTextArea"] textarea::placeholder { color:#929db0 !important; -webkit-text-fill-color:#929db0 !important; }
        [data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"] { border:1px solid #dfe5ef !important; border-radius:10px !important; background:#fff !important; box-shadow:none !important; }
        [data-testid="stTextInputRootElement"]:focus-within, [data-testid="stTextAreaRootElement"]:focus-within { border-color:#7080df !important; box-shadow:0 0 0 3px #6478dc20 !important; }
        [data-testid="stForm"] { border:1px solid #e2e8f1 !important; border-radius:16px !important; background:#fff !important; padding:18px 20px !important; box-shadow:0 7px 20px rgba(24,43,78,.04); }
        .stButton > button, .stFormSubmitButton > button { border-radius:10px !important; border:1px solid #dfe5f0 !important; background:#fff !important; color:#35445d !important; font-weight:600 !important; transition:all .16s ease; }
        .stButton > button:hover, .stFormSubmitButton > button:hover { border-color:#8795e9 !important; color:#4259c0 !important; background:#f6f7ff !important; }
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] { border:1px solid #5268cf !important; background:linear-gradient(110deg,#5369d0,#695fce) !important; color:#fff !important; box-shadow:0 5px 13px #5369d033; }
        .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover { border-color:#455abd !important; background:linear-gradient(110deg,#455dc4,#5a51be) !important; color:#fff !important; }
        [data-testid="stTextInput"] [data-baseweb="input"] > div, [data-testid="stTextArea"] [data-baseweb="textarea"] > div,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div { border:1px solid #dfe5ef !important; border-radius:10px !important; background:#fff !important; box-shadow:none !important; }
        [data-testid="stTextInput"] [data-baseweb="input"] > div:focus-within, [data-testid="stTextArea"] [data-baseweb="textarea"] > div:focus-within { border-color:#7080df !important; box-shadow:0 0 0 3px #6478dc20 !important; }
        [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
        [data-testid="stPlotlyChart"] { border:1px solid #e8edf4; border-radius:14px; padding:8px; background:#fff; }
        @media (max-width: 700px) { .hero { padding:18px; } .card { padding:15px; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def badge(label: str, color: str, *, muted: bool = False) -> str:
    background = f"{color}18" if not muted else "#eef1f6"
    text_color = "#65738a" if muted else color
    border = f"{color}40" if not muted else "#e1e6ee"
    return (
        f'<span class="badge" style="color:{text_color};background:{background};'
        f'border-color:{border}">{label}</span>'
    )


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">GitHub Issue Intelligence</div>'
        f'<div class="hero-title">{title}</div><p class="hero-sub">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="footer"><b>Team modules</b> · M1 Data collection & cleaning · '
        'M2 Classification & labels · M3 Duplicate detection <i>(planned)</i> · '
        'M4 Summarization & priority · M5 Integration & dashboard</div>',
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def chart_theme(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif", color="#5e6f88"),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, linecolor="#e3e8f1", tickfont_color="#6e7d93")
    fig.update_yaxes(gridcolor="#edf1f6", zeroline=False, tickfont_color="#6e7d93")
    return fig


def page_analyze() -> None:
    page_header("Analyze an issue", "Turn an issue report into a triage-ready summary and priority.")
    examples = {
        "Startup crash": (
            "Flask crashes on startup after a fresh install",
            "After installing Flask in a clean environment, the application crashes immediately on startup with ImportError: cannot import name 'url_quote'. Python 3.12, Flask 3.0.",
            "bug",
        ),
        "Docs typo": (
            "Typo in the quickstart documentation",
            "The quickstart guide has a typo in the application setup example. The example works after correcting the spelling.",
            "documentation",
        ),
        "How-to question": (
            "How do I access a query parameter in a route?",
            "I am learning Flask and would like to know the recommended way to read a query parameter from a view.",
            "",
        ),
        "Security / XSS": (
            "Potential XSS when rendering untrusted input",
            "A cross-site scripting (XSS) vulnerability may allow an attacker to execute injected JavaScript when an application renders untrusted input.",
            "security",
        ),
        "Slow / memory leak": (
            "Memory usage grows during long requests",
            "The application becomes slow over time. Memory usage keeps growing during long-running requests and eventually approaches the system limit.",
            "performance",
        ),
    }
    for label, (title, description, labels) in examples.items():
        if st.session_state.get("example_name") == label:
            st.session_state["issue_title"] = title
            st.session_state["issue_description"] = description
            st.session_state["issue_labels"] = labels
            st.session_state["issue_comments"] = ""
            st.session_state["example_name"] = ""
            st.session_state.pop("last_analysis", None)
            st.session_state.pop("last_input", None)
            break
    st.markdown('<div class="section-label">Try a demo input</div>', unsafe_allow_html=True)
    buttons = st.columns(5)
    for col, label in zip(buttons, examples):
        col.button(label, key=f"example_{label}", width="stretch", on_click=lambda n=label: st.session_state.update(example_name=n))

    with st.form("issue_analysis_form"):
        title = st.text_input("Issue title", key="issue_title", placeholder="e.g. Flask crashes on startup")
        description = st.text_area("Description", key="issue_description", height=180, placeholder="Describe the issue, expected behavior, errors, and environment...")
        labels = st.text_input("Existing labels (optional)", key="issue_labels", placeholder="bug, needs-triage")
        comments_text = st.text_area("Comments (optional, one per line)", key="issue_comments", height=95)
        submitted = st.form_submit_button("Analyze issue", type="primary", width="stretch")

    if submitted:
        st.session_state.pop("last_analysis", None)
        st.session_state.pop("last_input", None)
        if not title.strip() and not description.strip():
            st.warning("Add an issue title or description to begin.")
        else:
            try:
                analyze = load_analyzer()
                st.session_state["last_analysis"] = analyze(
                    title=title,
                    description=description,
                    labels=labels,
                    comments=[line.strip() for line in comments_text.splitlines() if line.strip()],
                    priority_mode="hybrid",
                )
                st.session_state["last_input"] = {
                    "title": title,
                    "description": description,
                    "labels": labels,
                    "comments": [line.strip() for line in comments_text.splitlines() if line.strip()],
                }
            except Exception:
                logger.exception("Issue analysis failed")
                st.error("Analysis could not be completed. Check that the project model files and dependencies are available.")

    result = st.session_state.get("last_analysis")
    if not result:
        st.info("Enter an issue above, or choose one of the demo inputs to preview the analyzer.")
        return

    st.markdown("---")
    st.subheader(result.get("title") or "Issue analysis")
    category = result.get("category") or "Unavailable"
    category_color = CATEGORY_COLORS.get(category, "#708096")
    priority = result.get("priority") or "Unavailable"
    priority_color = PRIORITY_COLORS.get(priority, "#708096")
    st.markdown(
        f"{badge(category, category_color, muted=category == 'Unavailable')} "
        f"{badge('Label: ' + str(result.get('suggested_label') or 'Unavailable'), category_color, muted=not bool(result.get('suggested_label')))} "
        f"{badge(priority, priority_color, muted=priority == 'Unavailable')}",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="card"><div class="section-label">Issue summary</div>', unsafe_allow_html=True)
        st.write(result.get("summary") or "No summary was produced.")
        st.markdown("</div>", unsafe_allow_html=True)
        if result.get("key_error"):
            st.markdown('<div class="card"><div class="section-label">Key error</div>', unsafe_allow_html=True)
            st.code(str(result["key_error"]), language="text")
            st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card"><div class="section-label">Environment</div>', unsafe_allow_html=True)
        environment = result.get("environment") or {}
        if environment:
            st.json(environment, expanded=True)
        else:
            st.caption("No Python, Flask, or Werkzeug version was found in the issue text.")
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="section-label">Discussion summary</div>', unsafe_allow_html=True)
        st.write(result.get("discussion_summary") or "No comments were provided.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Why this priority?")
    why_col, chart_col = st.columns([1.1, 1])
    with why_col:
        reasons = result.get("priority_reasons") or []
        if reasons:
            for reason in reasons:
                match = re.search(r"\(([+-]\d+)\)", str(reason))
                reason_tag = match.group(1) if match else ("override" if "Hard-Critical" in str(reason) else "signal")
                st.markdown(
                    f'<div class="reason-item"><b style="color:#5672c8">{reason_tag}</b> &nbsp;{reason}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("The analyzer returned no priority reasons.")
        agreement = str(result.get("priority_agreement") or result.get("agreement") or "Agreement not provided")
        agrees = "agree" in agreement.lower() and "disagree" not in agreement.lower()
        st.markdown(
            badge("Rules and model agree" if agrees else "Disagree - review manually",
                  "#2e9d72" if agrees else "#d99b18"),
            unsafe_allow_html=True,
        )
        st.caption(agreement)
    with chart_col:
        probabilities = result.get("priority_probabilities") or {}
        prob_df = pd.DataFrame({
            "Priority": PRIORITIES,
            "Probability": [float(probabilities.get(level, 0) or 0) for level in PRIORITIES],
        })
        fig = px.bar(prob_df, x="Probability", y="Priority", orientation="h",
                     color="Priority", color_discrete_map=PRIORITY_COLORS, text="Probability")
        fig.update_traces(texttemplate="%{text:.0%}", textposition="outside", cliponaxis=False)
        fig.update_xaxes(tickformat=".0%", range=[0, max(1.05, float(prob_df["Probability"].max()) * 1.2)])
        fig.update_layout(showlegend=False, yaxis={"categoryorder": "array", "categoryarray": PRIORITIES[::-1]})
        st.plotly_chart(chart_theme(fig, 245), width="stretch")
        st.caption(f"Priority method: {result.get('priority_method', 'not reported')} · score: {result.get('priority_score', 'not reported')}")

    if st.toggle("Compare Rules, Model, and Hybrid", key="compare_modes"):
        saved = st.session_state.get("last_input", {})
        try:
            analyze = load_analyzer()
            comparisons = {
                mode.title(): analyze(
                    title=saved.get("title", ""),
                    description=saved.get("description", ""),
                    labels=saved.get("labels", ""),
                    comments=saved.get("comments", []),
                    priority_mode=mode,
                )
                for mode in ("rules", "model", "hybrid")
            }
            cols = st.columns(3)
            for col, (mode, analysis) in zip(cols, comparisons.items()):
                with col:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown(f"**{mode}**")
                    st.markdown(badge(analysis.get("priority", "Unavailable"), PRIORITY_COLORS.get(analysis.get("priority"), "#708096")), unsafe_allow_html=True)
                    st.caption(f"Score: {analysis.get('priority_score', 'n/a')}")
                    st.write(analysis.get("priority_method", ""))
                    st.markdown("</div>", unsafe_allow_html=True)
        except Exception:
            logger.exception("Priority mode comparison failed")
            st.error("Mode comparison could not be completed. Please verify that the trained models are available.")

    payload = json.dumps(result, indent=2, ensure_ascii=False, default=str)
    st.download_button("Download analysis JSON", payload, file_name="issue-analysis.json", mime="application/json")


def page_overview() -> None:
    page_header("Repository overview", "A data-backed snapshot of the pallets/flask issue tracker.")
    df = merged_issues()
    comments = load_project_data()["comments"]
    if df.empty:
        st.warning("Issue data is unavailable. Check that cleaned_issues.csv exists at the project root.")
        return
    categories = ["All"] + sorted(value for value in df["category"].dropna().unique() if value)
    priorities = ["All"] + [p for p in PRIORITIES if p in set(df["predicted_priority"])]
    years = ["All"] + sorted(df["year"].dropna().astype(int).unique().tolist(), reverse=True)
    c1, c2, c3 = st.columns(3)
    category_filter = c1.selectbox("Category", categories)
    priority_filter = c2.selectbox("Priority", priorities)
    year_filter = c3.selectbox("Year", years)
    filtered = df.copy()
    if category_filter != "All":
        filtered = filtered[filtered["category"] == category_filter]
    if priority_filter != "All":
        filtered = filtered[filtered["predicted_priority"] == priority_filter]
    if year_filter != "All":
        filtered = filtered[filtered["year"] == year_filter]

    total = len(filtered)
    metrics = st.columns(6)
    with metrics[0]:
        render_kpi("Issues", f"{total:,}", "Filtered issue records")
    with metrics[1]:
        render_kpi("Comments", f"{len(comments):,}", "Comments file rows")
    for col, level in zip(metrics[2:], PRIORITIES):
        count = int((filtered["predicted_priority"] == level).sum())
        pct = count / total * 100 if total else 0
        with col:
            render_kpi(level, f"{pct:.1f}%", f"{count:,} issues")

    if filtered.empty:
        st.info("No issues match the selected filters.")
        return
    c1, c2 = st.columns(2)
    with c1:
        counts = filtered["category"].replace("", "Unclassified").value_counts().rename_axis("Category").reset_index(name="Issues")
        fig = px.pie(counts, names="Category", values="Issues", hole=.56,
                     color="Category", color_discrete_map=CATEGORY_COLORS)
        st.plotly_chart(chart_theme(fig), width="stretch")
    with c2:
        pcounts = filtered["predicted_priority"].value_counts().reindex(PRIORITIES, fill_value=0).rename_axis("Priority").reset_index(name="Issues")
        fig = px.bar(pcounts, x="Priority", y="Issues", color="Priority", color_discrete_map=PRIORITY_COLORS, text="Issues")
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart_theme(fig), width="stretch")
    yearly = filtered.dropna(subset=["year"]).groupby("year", as_index=False).size().rename(columns={"size": "Issues"})
    fig = px.area(yearly, x="year", y="Issues", markers=True, color_discrete_sequence=["#5878df"])
    fig.update_xaxes(dtick=1)
    st.plotly_chart(chart_theme(fig, 280), width="stretch")
    st.caption("Charts use the prepared issue and priority CSV exports; filters apply to all charts.")


def page_explorer() -> None:
    page_header("Issue explorer", "Search, filter, and inspect individual repository issues.")
    df = merged_issues()
    if df.empty:
        st.warning("Issue data is unavailable. Check cleaned_issues.csv.")
        return
    search = st.text_input("Search title and description", placeholder="Search for a traceback, feature, or keyword...")
    a, b, c = st.columns(3)
    category = a.multiselect("Category", sorted(value for value in df["category"].unique() if value), default=[])
    priority = b.multiselect("Priority", [p for p in PRIORITIES if p in set(df["predicted_priority"])], default=[])
    year_values = sorted(df["year"].dropna().astype(int).unique().tolist())
    years = c.multiselect("Created year", year_values, default=[])
    filtered = df.copy()
    if category:
        filtered = filtered[filtered["category"].isin(category)]
    if priority:
        filtered = filtered[filtered["predicted_priority"].isin(priority)]
    if years:
        filtered = filtered[filtered["year"].isin(years)]
    if search.strip():
        query = search.strip()
        mask = filtered["title"].str.contains(query, case=False, na=False, regex=False) | filtered["description"].str.contains(query, case=False, na=False, regex=False)
        filtered = filtered[mask]
    st.caption(f"{len(filtered):,} matching issues")
    display = filtered[["issue_number", "title", "category", "predicted_priority", "score", "created_at", "state"]].copy()
    display = display.rename(columns={"issue_number": "Issue", "title": "Title", "category": "Category", "predicted_priority": "Priority", "score": "Score", "created_at": "Created", "state": "State"})
    event = st.dataframe(
        display.reset_index(drop=True),
        width="stretch",
        hide_index=True,
        height=390,
        on_select="rerun",
        selection_mode="single-row",
        column_config={"Created": st.column_config.DatetimeColumn(format="YYYY-MM-DD"), "Score": st.column_config.NumberColumn(format="%.2f")},
    )
    selected_rows = getattr(getattr(event, "selection", None), "rows", [])
    if selected_rows:
        row = filtered.iloc[selected_rows[0]]
        issue_comments = comments_by_issue().get(_key(row["issue_id"]), [])
        st.markdown("---")
        st.subheader(f"#{row.get('issue_number', '')} · {row['title']}")
        details_left, details_right = st.columns([1.15, .85])
        with details_left:
            st.markdown("**Description**")
            st.write(row.get("description") or "No description.")
            st.markdown("**Labels**")
            st.write(row.get("labels") or "No labels")
        with details_right:
            st.markdown(f"**Category:** {row.get('category') or 'Unavailable'}")
            st.markdown(f"**Priority:** {row.get('predicted_priority') or 'Unavailable'}")
            st.markdown(f"**Score:** {row.get('score') if pd.notna(row.get('score')) else 'Unavailable'}")
            if row.get("reasons"):
                st.markdown("**Priority reason (prepared export)**")
                st.write(row["reasons"])
        st.markdown("**Full analysis**")
        try:
            analyze = load_analyzer()
            result = analyze(
                title=row["title"],
                description=row["description"],
                labels=row["labels"],
                comments=issue_comments,
                priority_mode="hybrid",
            )
            st.json(result, expanded=True)
        except Exception:
            logger.exception("On-demand issue analysis failed")
            st.warning("On-demand analysis is unavailable; showing the stored issue details instead.")
        with st.expander(f"Comments ({len(issue_comments)})", expanded=False):
            if issue_comments:
                for item in issue_comments:
                    st.markdown(f"- {item}")
            else:
                st.caption("No comments were found for this issue.")


def page_triage() -> None:
    page_header("Triage queue", "Prioritize the issues with the strongest urgency signals first.")
    df = merged_issues()
    if df.empty:
        st.warning("Issue data is unavailable. Check cleaned_issues.csv.")
        return
    df = df[df["predicted_priority"].isin(PRIORITIES)].copy()
    df["_priority_order"] = df["predicted_priority"].map({level: idx for idx, level in enumerate(PRIORITIES)})
    df = df.sort_values(["_priority_order", "score"], ascending=[True, False], na_position="last")
    high_only = st.toggle("Show High and Critical only", value=False)
    if high_only:
        df = df[df["predicted_priority"].isin(["High", "Critical"])]
    if df.empty:
        st.info("No issues match this queue filter.")
        return
    show = df[["issue_number", "title", "category", "predicted_priority", "score", "reasons"]].copy()
    show = show.rename(columns={"issue_number": "Issue", "title": "Title", "category": "Category", "predicted_priority": "Priority", "score": "Score", "reasons": "Reason"})
    event = st.dataframe(show.reset_index(drop=True), width="stretch", hide_index=True, height=380, on_select="rerun", selection_mode="single-row")
    rows = getattr(getattr(event, "selection", None), "rows", [])
    if rows:
        row = df.iloc[rows[0]]
        st.markdown("---")
        st.subheader(f"Maintainer feedback · issue #{row.get('issue_number', '')}")
        st.write(row["title"])
        with st.form("maintainer_feedback_form"):
            feedback = st.radio("Triage decision", ["Agree", "Change priority"], horizontal=True)
            corrected = st.selectbox("Correct priority", PRIORITIES, index=PRIORITIES.index(row["predicted_priority"]), disabled=feedback == "Agree")
            note = st.text_area("Optional note", placeholder="Why should this priority change?")
            save = st.form_submit_button("Save feedback", type="primary")
        if save:
            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "issue_id": _key(row.get("issue_id")),
                "issue_number": row.get("issue_number"),
                "title": row["title"],
                "predicted_priority": row["predicted_priority"],
                "maintainer_decision": feedback,
                "corrected_priority": corrected if feedback == "Change priority" else row["predicted_priority"],
                "note": note.strip(),
            }
            path = Path(__file__).resolve().parent / "corrections.csv"
            try:
                pd.DataFrame([record]).to_csv(path, mode="a", index=False, header=not path.exists(), encoding="utf-8")
                st.success(f"Feedback saved to {path.name}. Corrections are collected for future training review; they are not currently used to retrain the model.")
            except OSError as exc:
                st.error(f"Could not save feedback. Check write permissions for the dashboard folder. ({exc})")
    st.caption("Queue order uses the stored priority label and rule/model score. Maintainer corrections are collected as a future training dataset; online retraining is not implemented.")


def _parse_priority_blocks(text: str) -> dict[str, dict[str, Any]]:
    all_gold_text = text.split("SUBSET: RANDOM SUBSET ONLY", 1)[0]
    starts = list(re.finditer(r"---\s*(Baseline: ALWAYS-LOW MAJORITY CLASS|Method: RULE-BASED|Method: ML MODEL \(LOGISTIC REGRESSION\)|Method: HYBRID CONSENSUS)\s*---", all_gold_text))
    result: dict[str, dict[str, Any]] = {}
    names = {
        "Baseline: ALWAYS-LOW MAJORITY CLASS": "Always-Low",
        "Method: RULE-BASED": "Rules",
        "Method: ML MODEL (LOGISTIC REGRESSION)": "ML",
        "Method: HYBRID CONSENSUS": "Hybrid",
    }
    for index, match in enumerate(starts):
        block = all_gold_text[match.end():starts[index + 1].start() if index + 1 < len(starts) else len(all_gold_text)]
        label = names[match.group(1)]
        metrics: dict[str, Any] = {}
        patterns = {
            "Accuracy": r"Overall Accuracy\s*:\s*([\d.]+)%",
            "Within-one-level": r"Within-One-Level Accuracy\s*:\s*([\d.]+)%",
            "Macro-F1": r"Macro-F1 \(n>=5 classes\)\s*:\s*([\d.]+)",
        }
        for key, pattern in patterns.items():
            found = re.search(pattern, block)
            if found:
                metrics[key] = float(found.group(1)) / (100 if key != "Macro-F1" else 1)
        recall = re.search(r"Merged High\+Critical\s*:\s*Precision=[\d.]+%,\s*Recall=([\d.]+)%", block)
        if not recall:
            recall = re.search(r"High\+Critical\s+[\d.]+%\s+([\d.]+)%\s+[\d.]+", block)
        if recall:
            metrics["High+Critical recall"] = float(recall.group(1)) / 100
        matrix_match = re.search(
            r"Confusion Matrix \(Rows = Ground Truth Gold, Columns = Predicted\):\s*Labels order:.*?\n((?:\s*(?:Low|Medium|High|Critical)\s*:\s*[\d\s]+\n?)+)",
            block,
        )
        if matrix_match:
            rows = []
            for line in matrix_match.group(1).splitlines():
                values = re.search(r":\s*([\d\s]+)$", line)
                if values:
                    rows.append([int(item) for item in values.group(1).split()])
            if rows:
                metrics["matrix"] = rows
        result[label] = metrics
    return result


def _classification_accuracy(text: str) -> float | None:
    match = re.search(r"Weak-label test accuracy:\s*([0-9.]+)", text)
    return float(match.group(1)) if match else None


def _gold_support() -> dict[str, int]:
    path = ROOT / "summarization" / "data" / "priority_gold.csv"
    if not path.is_file():
        return {}
    gold = read_csv(str(path))
    if "gold_priority" not in gold.columns:
        return {}
    return gold["gold_priority"].value_counts().to_dict()


def page_evaluation() -> None:
    page_header("Model evaluation", "Results from the project evaluation artifacts — with the caveats kept in view.")
    priority_text, classification_text = evaluation_text()
    category_accuracy = _classification_accuracy(classification_text)
    if category_accuracy is None and not priority_text:
        st.warning("Evaluation reports are unavailable.")
        return
    if category_accuracy is not None:
        st.metric("Category accuracy against weak labels", f"{category_accuracy:.1%}")
        st.caption("This is weak-label agreement on a held-out split, not human-verified category accuracy.")
    metrics = _parse_priority_blocks(priority_text)
    if metrics:
        rows = []
        for name in ("Always-Low", "Rules", "ML", "Hybrid"):
            item = metrics.get(name, {})
            if item:
                rows.append({"Method": name, **{key: item.get(key) for key in ["Accuracy", "Within-one-level", "Macro-F1", "High+Critical recall"]}})
        table = pd.DataFrame(rows)
        for col in ["Accuracy", "Within-one-level", "High+Critical recall"]:
            if col in table.columns:
                table[col] = table[col].map(lambda v: f"{v:.1%}" if pd.notna(v) else "Not reported")
        if "Macro-F1" in table.columns:
            table["Macro-F1"] = table["Macro-F1"].map(lambda v: f"{v:.4f}" if pd.notna(v) else "Not reported")
        st.subheader("Priority results · all 130 gold issues")
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Macro-F1 follows the report's convention: only classes with at least five examples are included; Critical is not evaluable.")

        matrix_names = ["Rules", "ML", "Hybrid"]
        matrix_cols = st.columns(3)
        for col, name in zip(matrix_cols, matrix_names):
            matrix = metrics.get(name, {}).get("matrix")
            with col:
                st.markdown(f"**{name} confusion matrix**")
                if matrix:
                    fig = px.imshow(matrix, x=PRIORITIES, y=PRIORITIES, text_auto=True, aspect="auto",
                                    color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Gold", "color": "Issues"})
                    st.plotly_chart(chart_theme(fig, 300), width="stretch")
                else:
                    st.caption("Matrix not present in the report.")

        gold_counts = _gold_support()
        supports = [int(gold_counts.get(level, 0)) for level in PRIORITIES]
        always_low_matrix = [[count, 0, 0, 0] for count in supports]
        with st.expander("Always-Low baseline confusion matrix (derived from the supplied gold labels)"):
            fig = px.imshow(always_low_matrix, x=PRIORITIES, y=PRIORITIES, text_auto=True, aspect="auto",
                            color_continuous_scale="Blues", labels={"x": "Predicted", "y": "Gold", "color": "Issues"})
            st.plotly_chart(chart_theme(fig, 300), width="stretch")
        baseline_recall = metrics.get("Always-Low", {}).get("High+Critical recall")
        recall_text = f"{baseline_recall:.0%}" if baseline_recall is not None else "not reported"
        low_support = int(gold_counts.get("Low", 0))
        st.info(
            f"Always-Low scores high accuracy because {low_support} of the {sum(supports)} gold issues are Low; "
            f"it misses all High/Critical examples, so its High+Critical recall is {recall_text}."
        )
    else:
        st.warning("Could not read the priority method metrics from priority_evaluation.txt.")

    gold_counts = _gold_support()
    support_text = ", ".join(f"{gold_counts.get(level, 0)} {level}" for level in PRIORITIES) if gold_counts else "Gold-set counts unavailable"
    critical_count = int(gold_counts.get("Critical", 0))
    st.markdown(
        f"""
        <div class="card"><b>Limitations</b><ul>
        <li>Category targets are rule-made weak labels; the reported accuracy measures agreement with those labels, not human truth.</li>
        <li>The hand-labelled priority gold set is small and imbalanced: {support_text}.</li>
        <li>The project currently evaluates one repository (pallets/flask); results may not generalize to other projects.</li>
        <li>Critical-class quality cannot be measured from this gold set because it contains {critical_count} Critical examples.</li>
        </ul></div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()
    with st.sidebar:
        st.markdown("## 🧭 Issue Intelligence")
        st.caption("Fix the right bugs first.")
        page = st.radio(
            "Navigate",
            [
                "Analyze an Issue",
                "Repository Overview",
                "Issue Explorer",
                "Triage Queue",
                "Model Evaluation",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption("Repository: pallets/flask")
    pages = {
        "Analyze an Issue": page_analyze,
        "Repository Overview": page_overview,
        "Issue Explorer": page_explorer,
        "Triage Queue": page_triage,
        "Model Evaluation": page_evaluation,
    }
    try:
        pages[page]()
    except Exception:
        logger.exception("Dashboard page failed: %s", page)
        st.error("This page could not be loaded. Check that the project data files are valid and available.")
    footer()


if __name__ == "__main__":
    main()
