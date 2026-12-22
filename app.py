"""
SARMAYA GUIDE | Interactive Financial Planning Platform
Goal-based savings, scenario analysis and financial education for Pakistan.

Run locally:   streamlit run app.py
Deploy:        push app.py + requirements.txt to GitHub, then create the app on Streamlit Community Cloud.

Educational prototype only. It does not execute trades, hold client money, connect to live
market feeds or give licensed investment advice. All return, inflation, fee and risk numbers
are editable illustrations.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:  # friendly message instead of a crash if requirements.txt was not installed
    st.set_page_config(page_title="Sarmaya Guide")
    st.error(
        "Plotly is not installed. Make sure the file in your GitHub repository is named exactly "
        "`requirements.txt` (not `requirements.txt.txt`) and that it contains `plotly`, then reboot the app."
    )
    st.stop()


# =====================================================================
# PAGE CONFIGURATION & DESIGN
# =====================================================================

st.set_page_config(
    page_title="Sarmaya Guide | Financial Planning",
    page_icon=":material/explore:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Colour theme, set here so that no separate config file is needed.
_THEME = {"theme.base": "light", "theme.primaryColor": "#0f766e", "theme.backgroundColor": "#f6f8fb",
          "theme.secondaryBackgroundColor": "#eef2f7", "theme.textColor": "#0f1f33", "client.toolbarMode": "minimal"}
if any(st.get_option(k) != v for k, v in _THEME.items()):
    for _k, _v in _THEME.items():
        st._config.set_option(_k, _v)
    st.rerun()


TEAL, DEEP, GOLD, RED, SLATE = "#0f766e", "#0b1f33", "#c98a1b", "#c2414b", "#64748b"
C_GROWTH, C_INCOME, C_SAFE = "#c98a1b", "#14a38f", "#1e3a5f"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, .stApp, button, input, textarea { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
    .stApp { background: #f6f8fb; color: #0f1f33; }
    /* Streamlit's own top bar: make it see-through so it never covers the page */
    header[data-testid="stHeader"] { background: transparent; }
    [data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"] { display: none; }
    .block-container { padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1280px; }
    h1, h2, h3, h4 { color: #0b1f33; letter-spacing: -.02em; }
    .stApp h2 { font-size: 1.3rem !important; } .stApp h3 { font-size: 1.1rem !important; }

    [data-testid="stSidebar"] { background: #0b1f33; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span { color: #cbd8e6; }
    [data-testid="stSidebar"] div.stButton > button { justify-content: flex-start; background: transparent; border: 0;
        border-radius: 8px; min-height: 2.5rem; font-weight: 500; }
    [data-testid="stSidebar"] div.stButton > button > div { justify-content: flex-start; }
    [data-testid="stSidebar"] div.stButton > button:hover { background: #15314d; }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] { background: #0f766e; }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] * { color: #fff; }
    .logo { display:flex; gap:10px; align-items:center; margin: 0 0 22px; }
    .logo-mark { width:36px; height:36px; border-radius:10px; background:#0f766e; color:#fff; font-weight:800;
        display:flex; align-items:center; justify-content:center; }
    .logo-name { color:#fff; font-weight:800; font-size:1.05rem; line-height:1.2; }
    .logo-sub { color:#8fa6bd; font-size:.72rem; }
    .side-card { border:1px solid #1f3d5c; background:#102a45; border-radius:12px; padding:14px; margin-top:18px; font-size:.82rem; color:#8fa6bd; }
    .side-card b { display:block; color:#fff; font-size:1rem; margin:2px 0; }
    .bar { height:6px; background:#23415f; border-radius:99px; margin:10px 0 6px; overflow:hidden; }
    .bar i { display:block; height:100%; background:#2dd4bf; }

    .page-title { font-size:1.6rem; font-weight:800; color:#0b1f33; letter-spacing:-.03em; line-height:1.25; }
    .page-sub { color:#64748b; font-size:.9rem; }
    .rule { border-bottom:1px solid #e2e8f0; margin:12px 0 20px; }
    .section { margin: 4px 0 14px; } .section h2 { margin:0; padding:0; } .section p { color:#64748b; font-size:.88rem; margin:2px 0 0; }

    [data-testid="stVerticalBlockBorderWrapper"]:has(.panel-title), .st-key-panel { background:#fff; }
    div[class*="st-key-panel"] { background:#fff; border-radius:12px; box-shadow:0 1px 3px rgba(15,31,51,.05); }
    .panel-title { font-weight:700; font-size:.98rem; color:#0b1f33; }
    .panel-sub { color:#64748b; font-size:.8rem; }

    .kpi { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:16px 18px; box-shadow:0 1px 3px rgba(15,31,51,.05); min-height:118px; margin-bottom:8px; }
    .metric-label { color:#64748b; font-size:.75rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }
    .metric-value { color:#0b1f33; font-size:1.55rem; font-weight:800; margin:6px 0 2px; white-space:nowrap; }
    .metric-sub { color:#64748b; font-size:.78rem; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:14px 16px; }
    [data-testid="stMetricValue"] { font-size:1.45rem; font-weight:800; }

    .status { display:flex; gap:14px; align-items:center; background:#fff; border:1px solid #e2e8f0; border-left:5px solid #0f766e;
        border-radius:12px; padding:14px 18px; margin:6px 0 16px; }
    .status.warn { border-left-color:#c98a1b; }
    .badge { background:#ccfbf1; color:#115e59; border-radius:99px; padding:4px 12px; font-size:.75rem; font-weight:700; white-space:nowrap; }
    .status.warn .badge { background:#fef3c7; color:#854d0e; }
    .info-panel { background:#ecfdf8; border:1px solid #b7ebdd; border-radius:10px; padding:12px 15px; color:#134e4a; margin:8px 0; }
    .warning-panel { background:#fffbeb; border:1px solid #fde3a7; border-radius:10px; padding:12px 15px; color:#713f12; margin:8px 0; }
    .card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:15px 17px; height:100%; margin-bottom:8px; }
    .card h4 { margin:0 0 6px; padding:0; color:#0f766e; font-size:.95rem; }
    .card p { margin:0; font-size:.86rem; color:#475569; }
    .price { font-size:1.6rem; font-weight:800; color:#0b1f33; }
    .chip { display:inline-block; padding:4px 12px; border-radius:999px; margin:3px 4px 3px 0; font-size:.8rem; font-weight:600; }
    .chip.on { background:#0f766e; color:white; } .chip.off { background:#e8edf3; color:#7b8a9c; } .chip.gold { background:#fef3c7; color:#854d0e; }

    div[data-testid="stTabs"] button p { font-weight:600; }
    div.stButton > button, div.stDownloadButton > button { border-radius:8px; font-weight:600; }
    .footer-note { color:#8492a6; font-size:.76rem; }
    @media (max-width:760px) { .block-container { padding-left:1rem; padding-right:1rem; } .metric-value { font-size:1.3rem; } }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# SMALL UI HELPERS (written to work on old and new Streamlit versions)
# =====================================================================

def _streamlit_version() -> tuple:
    nums = []
    for part in st.__version__.split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    return tuple(nums)


# Streamlit 1.50+ uses width="stretch"; older versions use use_container_width=True.
WIDTH_KW = {"width": "stretch"} if _streamlit_version() >= (1, 50) else {"use_container_width": True}


def show(fig: go.Figure, height: int | None = None) -> None:
    """Draw a Plotly figure full width on any Streamlit version."""
    fig.update_layout(
        margin=dict(t=44 if fig.layout.title.text else 12, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.2),
        font=dict(family="Inter, system-ui, sans-serif", color="#334155", size=12),
    )
    fig.update_yaxes(gridcolor="#e8edf3", zeroline=False)
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, **WIDTH_KW)


def table(df: pd.DataFrame) -> None:
    """Plain, version-safe table (no pandas Styler, so no jinja2 needed)."""
    st.dataframe(df, hide_index=True, **WIDTH_KW)


def editor(df: pd.DataFrame, key: str, **kwargs) -> pd.DataFrame:
    return st.data_editor(df, key=key, **WIDTH_KW, **kwargs)


def card(title: str, body: str) -> str:
    return f'<div class="card"><h4>{title}</h4><p>{body}</p></div>'


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f'<div class="kpi"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def panel(key: str, title: str, sub: str):
    """A real bordered container, so charts sit inside their card."""
    box = st.container(border=True, key=f"panel_{key}")
    box.markdown(f'<div class="panel-title">{title}</div><div class="panel-sub">{sub}</div>', unsafe_allow_html=True)
    return box


def info(text: str) -> None:
    st.markdown(f'<div class="info-panel">{text}</div>', unsafe_allow_html=True)


def warn(text: str) -> None:
    st.markdown(f'<div class="warning-panel">{text}</div>', unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str) -> None:
    """Compact section heading used inside pages."""
    st.markdown(f'<div class="section"><h2>{title}</h2><p>{text}</p></div>', unsafe_allow_html=True)


# =====================================================================
# FINANCIAL CALCULATION FUNCTIONS
# =====================================================================

ASSET_KEYS = ["growth", "income", "safe"]
ASSET_LABELS = {
    "growth": "Growth investments",
    "income": "Income investments",
    "safe": "Capital-preservation investments",
}

# Illustrative annual nominal return assumptions. These are not live rates.
DEFAULT_RETURNS = {
    "Conventional": {"growth": 0.14, "income": 0.11, "safe": 0.09},
    "Shariah-compliant": {"growth": 0.14, "income": 0.10, "safe": 0.085},
}
ASSET_VOL = np.array([0.22, 0.04, 0.01])  # illustrative yearly volatility: growth, income, safe

GLIDE_PATH = [
    (5.0, 0.70, 0.20, 0.10),
    (3.0, 0.50, 0.30, 0.20),
    (2.0, 0.30, 0.35, 0.35),
    (1.0, 0.15, 0.30, 0.55),
    (0.25, 0.05, 0.15, 0.80),
    (0.0, 0.00, 0.00, 1.00),
]
GLIDE_LABELS = ["More than 5 years", "3 to 5 years", "2 to 3 years", "1 to 2 years",
                "Last 12 months", "Last 3 months"]
RISK_LEVELS = ["Cautious", "Moderate", "Balanced", "Growth-oriented"]
RISK_GROWTH_CAP = {"Cautious": 0.35, "Moderate": 0.55, "Balanced": 0.70, "Growth-oriented": 0.85}
RISK_VOL = {"Cautious": 0.07, "Moderate": 0.11, "Balanced": 0.16, "Growth-oriented": 0.21}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def money(value: float) -> str:
    return f"Rs {value:,.0f}"


def future_value(present_value: float, annual_inflation: float, years: float) -> float:
    return present_value * ((1 + annual_inflation) ** years)


def monthly_payment_general(target: float, months: int, annual_return: float,
                            initial_amount: float = 0.0, inflows: Dict[int, float] | None = None) -> float:
    """Monthly end-of-month saving needed to reach `target`, with optional one-off inflows {month: amount}."""
    if months <= 0:
        return max(0.0, target - initial_amount - sum((inflows or {}).values()))
    r = (1 + annual_return) ** (1 / 12) - 1
    future_money = initial_amount * ((1 + r) ** months)
    for m, amount in (inflows or {}).items():
        if 1 <= m <= months:
            future_money += amount * ((1 + r) ** (months - m))
    remaining = max(0.0, target - future_money)
    if abs(r) < 1e-10:
        return remaining / months
    return remaining / ((((1 + r) ** months) - 1) / r)


def monthly_payment_needed(target: float, months: int, annual_return: float, initial_amount: float = 0.0,
                           lump_sum_month: int = 0, lump_sum_amount: float = 0.0) -> float:
    inflows = {lump_sum_month: lump_sum_amount} if lump_sum_amount > 0 and lump_sum_month > 0 else {}
    return monthly_payment_general(target, months, annual_return, initial_amount, inflows)


def glide_allocation(years_left: float, fixed_deadline: bool) -> Dict[str, float]:
    """Date-based allocation. Flexible goals keep a slightly longer growth runway."""
    if not fixed_deadline:
        years_left += 0.75
    if years_left >= 5:
        row = GLIDE_PATH[0]
    elif years_left >= 3:
        row = GLIDE_PATH[1]
    elif years_left >= 2:
        row = GLIDE_PATH[2]
    elif years_left >= 1:
        row = GLIDE_PATH[3]
    elif years_left > 0.25:
        row = GLIDE_PATH[4]
    else:
        row = GLIDE_PATH[5]
    return {"growth": row[1], "income": row[2], "safe": row[3]}


def investment_mix(style: str, years_left: float, risk_level: str, fixed_deadline: bool) -> Dict[str, float]:
    """Date-based glide path combined with a risk-suitability cap on growth."""
    base = glide_allocation(years_left, fixed_deadline)
    growth = min(base["growth"], RISK_GROWTH_CAP[risk_level])
    remainder = 1 - growth
    non_growth = base["income"] + base["safe"]
    income_share = 0.0 if non_growth <= 0 else base["income"] / non_growth
    income = remainder * income_share
    return {"growth": growth, "income": income, "safe": remainder - income}


def style_returns(style: str) -> np.ndarray:
    conv, isl = DEFAULT_RETURNS["Conventional"], DEFAULT_RETURNS["Shariah-compliant"]
    if style == "Conventional":
        rates = conv
    elif style == "Shariah-compliant":
        rates = isl
    else:
        rates = {k: (conv[k] + isl[k]) / 2 for k in conv}
    return np.array([rates[k] for k in ASSET_KEYS])


def weighted_return(style: str, allocations: Dict[str, float]) -> float:
    rates = style_returns(style)
    return float(sum(allocations[k] * rates[i] for i, k in enumerate(ASSET_KEYS)))


def portfolio_rows(style: str, mix: Dict[str, float]) -> pd.DataFrame:
    names = {"growth": "Equity / growth funds", "income": "Income funds / Sukuk",
             "safe": "T-bills / savings instruments"}
    islamic_names = {"growth": "Islamic equity funds", "income": "Islamic income funds / Sukuk",
                     "safe": "Islamic money-market / eligible low-risk funds"}
    rows = []
    for category, weight in mix.items():
        if style == "Blended":
            rows.append({"Investment category": f"Conventional - {names[category]}", "Allocation": weight * 50})
            rows.append({"Investment category": f"Shariah-compliant - {islamic_names[category]}", "Allocation": weight * 50})
        elif style == "Shariah-compliant":
            rows.append({"Investment category": islamic_names[category], "Allocation": weight * 100})
        else:
            rows.append({"Investment category": names[category], "Allocation": weight * 100})
    return pd.DataFrame(rows)


def monte_carlo_success(goal: float, months: int, monthly_contribution: float, initial_amount: float,
                        expected_return: float, volatility: float, simulations: int = 1500,
                        seed: int = 42) -> Tuple[float, np.ndarray]:
    """Quick one-asset Monte Carlo (lognormal monthly returns)."""
    if months <= 0:
        return float(initial_amount >= goal), np.array([initial_amount])
    rng = np.random.default_rng(seed)
    monthly_mu = (1 + expected_return) ** (1 / 12) - 1
    monthly_sigma = volatility / np.sqrt(12)
    values = np.full(simulations, initial_amount, dtype=float)
    for _ in range(months):
        shocks = rng.normal(monthly_mu - 0.5 * monthly_sigma ** 2, monthly_sigma, simulations)
        values = values * np.exp(shocks) + monthly_contribution
    return float(np.mean(values >= goal)), values


def build_monthly_projection(initial: float, contribution: float, months: int, annual_return: float,
                             inflows: Dict[int, float] | None = None) -> pd.DataFrame:
    rate = (1 + annual_return) ** (1 / 12) - 1
    balance = initial
    records = [{"Month": 0, "Projected balance": balance}]
    for month in range(1, months + 1):
        balance = balance * (1 + rate) + contribution + (inflows or {}).get(month, 0.0)
        records.append({"Month": month, "Projected balance": balance})
    return pd.DataFrame(records)


# =====================================================================
# GOAL CONFIGURATION (one object shared by every page)
# =====================================================================

@lru_cache(maxsize=4096)
def _mix_tuple(style: str, rem_months: int, risk: str, fixed: bool) -> Tuple[float, float, float]:
    m = investment_mix(style, rem_months / 12, risk, fixed)
    return (m["growth"], m["income"], m["safe"])


@dataclass(frozen=True)
class GoalConfig:
    name: str
    cost: float          # price today
    years: float
    fixed: bool
    saved: float
    infl: float          # decimal, e.g. 0.12
    style: str
    risk: str
    monthly: float       # what the user can save each month

    @property
    def months(self) -> int:
        return max(1, int(round(self.years * 12)))

    @property
    def future_cost(self) -> float:
        return future_value(self.cost, self.infl, self.years)

    def mix(self, years_left: float | None = None) -> Dict[str, float]:
        return investment_mix(self.style, self.years if years_left is None else years_left, self.risk, self.fixed)

    @property
    def path_return(self) -> float:
        """Average annual return along the glide path (money gets safer, so return falls over time)."""
        rates = style_returns(self.style)
        vals = [float(np.dot(_mix_tuple(self.style, self.months - t, self.risk, self.fixed), rates))
                for t in range(self.months)]
        return float(np.mean(vals))

    @property
    def needed_monthly(self) -> float:
        return monthly_payment_general(self.future_cost, self.months, self.path_return, self.saved)


GOAL_DEFAULTS = {
    "Wedding": dict(cost=1_500_000, years=3.0, infl=12.0, fixed="Fixed"),
    "Hajj / Umrah": dict(cost=1_250_000, years=2.0, infl=7.0, fixed="Fixed"),
    "Education": dict(cost=2_000_000, years=5.0, infl=11.0, fixed="Fixed"),
    "Home purchase": dict(cost=5_000_000, years=6.0, infl=10.0, fixed="Flexible"),
    "Business capital": dict(cost=2_500_000, years=3.0, infl=10.0, fixed="Flexible"),
    "Emergency reserve": dict(cost=500_000, years=1.0, infl=8.0, fixed="Flexible"),
    "Other goal": dict(cost=1_000_000, years=3.0, infl=10.0, fixed="Flexible"),
}


def apply_goal_defaults() -> None:
    d = GOAL_DEFAULTS[st.session_state.g_type]
    st.session_state.g_cost = int(d["cost"])
    st.session_state.g_years = float(d["years"])
    st.session_state.g_infl = float(d["infl"])
    st.session_state.g_fixed = d["fixed"]



def set_goal_cost(value: int) -> None:
    st.session_state.g_cost = int(value)


if "g_type" not in st.session_state:
    st.session_state.g_type = "Wedding"
    apply_goal_defaults()
    st.session_state.g_saved = 100_000
    st.session_state.g_style = "Conventional"
    st.session_state.g_risk = "Moderate"
    st.session_state.g_monthly = 52_000
    st.session_state.g_name = ""
    st.session_state.nav = "Overview"

# Values typed on a page stay when the user visits another page.
PAGE_DEFAULTS = dict(p_income=150_000, p_exp=90_000, p_debt=0, p_age=27, p_com=False, p_comamt=300_000,
                     p_commonth=12, p_fam=False, p_famamt=5_000, p_irr=False)
for _key, _default in PAGE_DEFAULTS.items():
    st.session_state[_key] = st.session_state.get(_key, _default)
for _key in ["g_name", "g_type", "g_cost", "g_years", "g_fixed", "g_infl", "g_saved", "g_monthly", "g_style", "g_risk"]:
    st.session_state[_key] = st.session_state[_key]


# =====================================================================
# SIDEBAR: NAVIGATION + YOUR GOAL
# =====================================================================

PAGE_INFO = {
    "Overview": (":material/dashboard:", "Your plan at a glance"),
    "Plan your goal": (":material/edit_note:", "Budget, funding sources and investment mix"),
    "Goal tools": (":material/tune:", "Price changes, protection and extra savings"),
    "Progress": (":material/trending_up:", "Compare what you have saved with the plan"),
    "Zakat": (":material/calculate:", "Zakat estimate and Shariah options"),
    "Reports": (":material/download:", "Download, save or restore your plan"),
    "About & pricing": (":material/info:", "How it works, assumptions and plans"),
}


def go_to(name: str) -> None:
    st.session_state.nav = name


page = st.session_state.nav

# Page header with the goal editor on the right
head, edit = st.columns([4, 1], vertical_alignment="bottom")
head.markdown(f'<div class="page-title">{page}</div><div class="page-sub">{PAGE_INFO[page][1]}</div>', unsafe_allow_html=True)
with edit.popover("Edit goal", icon=":material/edit:", **WIDTH_KW):
    st.selectbox("What are you saving for?", list(GOAL_DEFAULTS), key="g_type", on_change=apply_goal_defaults)
    if st.session_state.g_type == "Other goal":
        st.text_input("Name your goal", key="g_name", placeholder="e.g. Master's degree")
    st.number_input("Estimated cost today (PKR)", min_value=1000, max_value=1_000_000_000, step=25_000, key="g_cost")
    st.slider("When will you need the money? (years)", 0.25, 20.0, step=0.25, key="g_years")
    st.radio("Is the date fixed?", ["Fixed", "Flexible"], horizontal=True, key="g_fixed")
    st.number_input("Already saved (PKR)", min_value=0, max_value=1_000_000_000, step=10_000, key="g_saved")
    st.number_input("You can save each month (PKR)", min_value=0, max_value=100_000_000, step=1_000, key="g_monthly")
    st.slider("Estimated yearly price increase (%)", 0.0, 25.0, step=0.5, key="g_infl")
    st.selectbox("Investment preference", ["Conventional", "Shariah-compliant", "Blended"], key="g_style")
    st.selectbox("Risk comfort", RISK_LEVELS, key="g_risk")
st.markdown('<div class="rule"></div>', unsafe_allow_html=True)


cfg = GoalConfig(
    name=(st.session_state.g_name.strip() or "Other goal") if st.session_state.g_type == "Other goal" else st.session_state.g_type,
    cost=float(st.session_state.g_cost), years=float(st.session_state.g_years),
    fixed=st.session_state.g_fixed == "Fixed", saved=float(st.session_state.g_saved),
    infl=float(st.session_state.g_infl) / 100, style=st.session_state.g_style,
    risk=st.session_state.g_risk, monthly=float(st.session_state.g_monthly),
)
today = pd.Timestamp.today().normalize()
goal_date = today + pd.DateOffset(months=cfg.months)

with st.sidebar:
    st.markdown('<div class="logo"><div class="logo-mark">SG</div><div><div class="logo-name">Sarmaya Guide</div>'
                '<div class="logo-sub">Goal-based planning</div></div></div>', unsafe_allow_html=True)
    for _name, (_icon, _) in PAGE_INFO.items():
        st.button(_name, icon=_icon, key=f"nav_{_name}", on_click=go_to, args=(_name,),
                  type="primary" if _name == page else "secondary", **WIDTH_KW)
    _pct = min(100.0, cfg.saved / cfg.future_cost * 100)
    st.markdown(f'<div class="side-card">ACTIVE GOAL<b>{html.escape(cfg.name)}</b>{money(cfg.future_cost)} by {goal_date:%b %Y}'
                f'<div class="bar"><i style="width:{_pct:.1f}%"></i></div>{_pct:.1f}% saved</div>', unsafe_allow_html=True)


# =====================================================================
# SIMULATION ENGINE (1,000 market paths, glide path applied month by month)
# =====================================================================

N_PATHS = 1000
STRATEGY_GLIDE = "Sarmaya glide path"
STRATEGIES = {
    STRATEGY_GLIDE: None,
    "Start mix held constant": "hold",
    "All growth": (1.0, 0.0, 0.0),
    "60% growth / 40% safe": (0.6, 0.0, 0.4),
    "30% growth / 70% safe": (0.3, 0.0, 0.7),
    "All safe": (0.0, 0.0, 1.0),
}
SCENARIOS = {"Normal markets": "normal", "2008-style crash": "crash", "2023-style inflation jump": "inflation"}


def weight_matrix(c: GoalConfig, N: int, strategy: str) -> np.ndarray:
    W = np.zeros((3, N))
    rule = STRATEGIES[strategy]
    for t in range(N):
        if rule is None:
            W[:, t] = _mix_tuple(c.style, N - t, c.risk, c.fixed)
        elif rule == "hold":
            W[:, t] = _mix_tuple(c.style, N, c.risk, c.fixed)
        else:
            W[:, t] = rule
    return W


def draw_paths(c: GoalConfig, H: int, scenario: str, crash_month: int, ret_shift: float,
               infl_shift: float, seed: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((3, N_PATHS, H))
    mu = style_returns(c.style) + ret_shift
    infl_mean = c.infl * 100 + infl_shift * 100
    if scenario == "inflation":
        mu = mu + np.array([-0.06, 0.02, 0.02])
        infl_mean += 10.0
    m_month = (1 + mu) ** (1 / 12) - 1
    r = m_month[:, None, None] + (ASSET_VOL / np.sqrt(12))[:, None, None] * z
    infl_i = np.clip(rng.normal(infl_mean, 3.0, N_PATHS), 0, None) / 100
    if scenario == "crash" and 1 <= crash_month <= H:
        r[0, :, crash_month - 1] = -0.40  # one-month fall of 40% in growth assets
    return r, infl_i


def path_parts(c: GoalConfig, N: int, r: np.ndarray, infl_i: np.ndarray, strategy: str,
               cost_mult: float, saved: float):
    W = weight_matrix(c, N, strategy)
    R = np.einsum("at,ait->it", W, r[:, :, :N])
    gross = 1 + R
    P = np.cumprod(gross[:, ::-1], axis=1)[:, ::-1]
    W0 = saved * P[:, 0]
    S = np.concatenate([P[:, 1:], np.ones((r.shape[1], 1))], axis=1)
    cost = c.cost * cost_mult * (1 + infl_i) ** (N / 12)
    return R, S, W0, cost


def simulate(c: GoalConfig, contrib: float, *, missed: int = 0, scenario: str = "normal", crash_pct: int = 80,
             strategy: str = STRATEGY_GLIDE, ret_shift: float = 0.0, infl_shift: float = 0.0,
             cost_mult: float = 1.0, months: int | None = None, extra: int = 0, saved: float | None = None) -> dict:
    N = months or c.months
    sv = c.saved if saved is None else saved
    crash_month = max(1, int(crash_pct / 100 * N))
    r, infl_i = draw_paths(c, N + extra, scenario, crash_month, ret_shift, infl_shift)
    R, S, W0, cost = path_parts(c, N, r, infl_i, strategy, cost_mult, sv)
    k = int(max(0, min(missed, N - 1)))
    A = S[:, k:].sum(axis=1)
    final = W0 + contrib * A
    return dict(N=N, r=r, infl_i=infl_i, R=R, S=S, W0=W0, cost=cost, A=A, k=k, final=final,
                score=float(np.mean(final >= cost)), strategy=strategy, cost_mult=cost_mult, saved=sv)


def fan_paths(sim: dict, contrib: float, saved: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N, R, k = sim["N"], sim["R"], sim["k"]
    w = np.full(R.shape[0], float(saved))
    paths = np.zeros((R.shape[0], N + 1))
    paths[:, 0] = w
    for t in range(N):
        w = w * (1 + R[:, t]) + (contrib if t >= k else 0.0)
        paths[:, t + 1] = w
    p10, p50, p90 = np.percentile(paths, [10, 50, 90], axis=0)
    return p10, p50, p90


def rescue_options(c: GoalConfig, sim: dict, contrib: float, aim: float) -> dict:
    """Three ready fixes with exact numbers: save more, move the date, or lower the target."""
    req = (sim["cost"] - sim["W0"]) / np.maximum(sim["A"], 1e-9)
    save_more = max(float(np.quantile(req, aim)), 0.0)
    lower_factor = float(np.quantile(sim["final"] / sim["cost"], 1 - aim))
    delay = None
    for e in range(0, 49):
        if e == 0:
            sc = sim["score"]
        else:
            _, Se, W0e, coste = path_parts(c, sim["N"] + e, sim["r"], sim["infl_i"], sim["strategy"],
                                           sim["cost_mult"], sim["saved"])
            sc = float(np.mean((W0e + contrib * Se[:, sim["k"]:].sum(axis=1)) >= coste))
        if sc >= aim:
            delay = e
            break
    return dict(save_more=save_more, delay=delay, lower_factor=lower_factor)


def safer_monthly(c: GoalConfig, aim: float, **kwargs) -> float:
    sim = simulate(c, 0.0, extra=0, **kwargs)
    req = (sim["cost"] - sim["W0"]) / np.maximum(sim["A"], 1e-9)
    return max(float(np.quantile(req, aim)), 0.0)


# =====================================================================
# PAGE: OVERVIEW
# =====================================================================

def page_overview() -> None:
    sim = simulate(cfg, cfg.monthly)
    need = cfg.needed_monthly
    safer = safer_monthly(cfg, 0.80)
    gap = max(0.0, need - cfg.monthly)

    if gap > 0:
        tone, label = "warn", "Needs attention"
        message = f"You are saving {money(gap)} a month less than the base plan needs."
    elif sim["score"] < 0.80:
        tone, label = "warn", "On track, low margin"
        message = f"You meet the base plan. For an 80% chance, plan on about {money(safer)} a month."
    else:
        tone, label = "", "On track"
        message = "Your monthly saving covers the plan under these assumptions."
    st.markdown(f'<div class="status {tone}"><span class="badge">{label}</span><span>{message}</span></div>', unsafe_allow_html=True)

    m = st.columns(4)
    kpi(m[0], "Goal amount", money(cfg.future_cost), f"{money(cfg.cost)} in today's prices")
    kpi(m[1], "Needed each month", money(need), f"You plan {money(cfg.monthly)}")
    kpi(m[2], "Saved so far", money(cfg.saved), f"{cfg.saved / cfg.future_cost * 100:.1f}% of the goal")
    kpi(m[3], "Chance of success", f"{sim['score'] * 100:.0f}%", "Simulated estimate, not a guarantee")

    left, right = st.columns([1.7, 1])
    with left:
        with panel("projection", "Projected savings", "Middle outcome and likely range from 1,000 simulated market paths"):
            p10, p50, p90 = fan_paths(sim, cfg.monthly, cfg.saved)
            dates = [today + pd.DateOffset(months=i) for i in range(cfg.months + 1)]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dates, y=p90, line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=dates, y=p10, line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(15,118,110,.14)", name="Likely range (80%)"))
            fig.add_trace(go.Scatter(x=dates, y=p50, name="Middle outcome", line=dict(color=TEAL, width=3)))
            fig.add_trace(go.Scatter(x=dates, y=[future_value(cfg.cost, cfg.infl, i / 12) for i in range(cfg.months + 1)],
                                     name="Goal price", line=dict(color=GOLD, width=2.5, dash="dash")))
            fig.update_layout(yaxis_title="PKR", hovermode="x unified")
            show(fig, 360)
    with right:
        with panel("mix", "Today's suggested mix", f"{cfg.style} · {cfg.risk} risk comfort"):
            mix = cfg.mix()
            fig = go.Figure(go.Pie(labels=["Growth", "Income", "Capital preservation"],
                                   values=[mix[k] * 100 for k in ASSET_KEYS], hole=.68, sort=False,
                                   marker=dict(colors=[C_GROWTH, C_INCOME, C_SAFE]), textinfo="percent"))
            fig.update_layout(annotations=[dict(text=f"<b>{cfg.years:g}</b><br>years left", x=.5, y=.5,
                                                showarrow=False, font=dict(size=15))])
            show(fig, 360)

    a, b = st.columns([1.7, 1])
    with a:
        with panel("milestones", "Milestones", "When the base plan reaches each share of your goal"):
            curve = build_monthly_projection(cfg.saved, max(cfg.monthly, 0), cfg.months, cfg.path_return)["Projected balance"]
            rows = []
            for share in (0.25, 0.50, 0.75, 1.00):
                hit = np.flatnonzero(curve.to_numpy() >= share * cfg.future_cost - 1)
                rows.append({"Milestone": f"{share * 100:.0f}% of goal", "Amount": money(share * cfg.future_cost),
                             "Expected by": f"{today + pd.DateOffset(months=int(hit[0])):%b %Y}" if len(hit) else "After goal date"})
            table(pd.DataFrame(rows))
    with b:
        with panel("next", "Next steps", "Make the plan stronger"):
            st.button("Review budget and funding", icon=":material/edit_note:", on_click=go_to, args=("Plan your goal",), **WIDTH_KW)
            st.button("Stress-test the plan", icon=":material/shield:", on_click=go_to, args=("Goal tools",), **WIDTH_KW)
            st.button("Log your progress", icon=":material/trending_up:", on_click=go_to, args=("Progress",), **WIDTH_KW)
            st.button("Download plan report", icon=":material/download:", on_click=go_to, args=("Reports",), **WIDTH_KW)


# PAGE: PLAN YOUR GOAL
# =====================================================================

def page_plan() -> None:
    hero("GOAL PLANNER", f"Plan: {cfg.name}", "Enter your details to see a savings and investment plan for your goal.")

    st.subheader("1. Your financial situation")
    c1, c2, c3 = st.columns(3)
    with c1:
        monthly_income = st.number_input("Monthly take-home income (PKR)", 0, 100_000_000, step=5_000, key="p_income", help="Your income after tax and other payroll deductions.")
        monthly_expenses = st.number_input("Essential monthly expenses (PKR)", 0, 100_000_000, step=5_000, key="p_exp", help="Include rent, food, utilities, transport and other necessary recurring costs.")
    with c2:
        current_debt = st.number_input("Monthly debt payments (PKR)", 0, 100_000_000, step=2_500, key="p_debt")
        age = st.number_input("Your age", 18, 100, key="p_age")
    with c3:
        st.markdown("**How comfortable are you with investment changes?**")
        st.write(f"{cfg.risk} (change it under Edit goal)")
        st.caption("Cautious = stability first. Moderate = limited ups and downs. Balanced = meaningful ups and downs "
                   "for growth. Growth-oriented = larger short-term losses for higher long-term potential.")

    st.markdown('<div class="info-panel"><b>Why we ask:</b> Income and essential expenses help estimate what you can realistically set aside. '
                'The app does not assume that all remaining cash should be invested; keep room for emergencies and unexpected costs.</div>', unsafe_allow_html=True)
    st.subheader("2. Other sources of goal funding")
    e1, e2 = st.columns(2)
    with e1:
        committee_enabled = st.checkbox("I participate in a committee (kameti)", key="p_com")
        committee_payout, committee_month = 0.0, 0
        if committee_enabled:
            st.session_state.p_commonth = min(st.session_state.p_commonth, cfg.months)
            committee_payout = st.number_input("Expected committee payout (PKR)", 0, 100_000_000, step=10_000, key="p_comamt")
            committee_month = st.number_input("Payout arrives in which month?", 1, cfg.months, key="p_commonth")
    with e2:
        family_enabled = st.checkbox("Family members will contribute", key="p_fam")
        family_monthly = 0.0
        if family_enabled:
            family_monthly = st.number_input("Combined family contribution per month (PKR)", 0, 100_000_000, step=1_000, key="p_famamt")
    irregular = st.checkbox("My income is irregular (freelance, business, seasonal, commission)", key="p_irr")
    annual_boost = 0.0
    if irregular:
        b1, b2 = st.columns(2)
        boost_amount = b1.number_input("Extra contribution each time (PKR)", 0, 100_000_000, 50_000, 5_000, key="p_boost")
        freq = b2.selectbox("How often?", ["Once a year", "Twice a year", "Quarterly"], key="p_freq")
        annual_boost = boost_amount * {"Once a year": 1, "Twice a year": 2, "Quarterly": 4}[freq]

    months = cfg.months
    future_goal = cfg.future_cost
    boost_monthly = annual_boost / months
    expected_return = cfg.path_return
    inflows = {int(committee_month): float(committee_payout)} if committee_enabled and committee_payout > 0 else {}
    needed_monthly = monthly_payment_general(future_goal, months, expected_return, cfg.saved, inflows)
    user_required = max(0.0, needed_monthly - family_monthly)
    projected_monthly = cfg.monthly + family_monthly + boost_monthly
    free_cash = monthly_income - monthly_expenses - current_debt
    if monthly_income > 0 and cfg.monthly > max(0, free_cash):
        affordability = "Review your budget"
    elif projected_monthly >= needed_monthly:
        affordability = "On track under the base assumptions"
    else:
        affordability = "A funding gap remains"
    gap = max(0.0, needed_monthly - projected_monthly)
    surplus = max(0.0, projected_monthly - needed_monthly)

    st.divider()
    st.subheader("3. Your Sarmaya plan")
    if monthly_income > 0 and free_cash < 0:
        st.warning("Your essential expenses and debt payments exceed your income. Stabilise cash flow and build an emergency reserve before a recurring investment.")
    if current_debt > 0 and monthly_income > 0 and current_debt > monthly_income * 0.35:
        st.warning("Your debt payments are high compared with income. Review affordability and high-cost debt before increasing investment.")

    k = st.columns(4)
    k[0].metric("Estimated future goal cost", money(future_goal))
    k[1].metric("Suggested total monthly saving", money(needed_monthly))
    k[2].metric("Your monthly contribution", money(cfg.monthly))
    k[3].metric("Average return along the glide path", f"{expected_return * 100:.1f}%")
    safer_total = safer_monthly(cfg, 0.80)
    st.caption(f"The suggested saving works if returns match the average. For an 80% chance of reaching the goal, plan on about {money(safer_total)} a month (see your goal outlook).")
    if gap <= 1:
        info(f"<b>Funding assessment: {affordability}.</b><br>Your planned funding is approximately sufficient under the base-case assumptions. Keep reviewing the plan as prices and returns change.")
    else:
        warn(f"<b>Funding assessment: {affordability}.</b><br>Your estimated monthly funding gap is <b>{money(gap)}</b>. See the 'Close the gap' tab.")

    tabs = st.tabs(["Investment mix", "Projection", "Goal outlook", "Close the gap", "Budget"])

    with tabs[0]:
        mix = cfg.mix()
        alloc_df = portfolio_rows(cfg.style, mix)
        a, b = st.columns([1.05, 1])
        with a:
            fig = px.pie(alloc_df, names="Investment category", values="Allocation", hole=0.62,
                         color_discrete_sequence=["#176b59", "#4c9b83", "#9bc8b8", "#d5e7df", "#52798b", "#b8cbd2"])
            fig.update_layout(height=330, legend=dict(orientation="h", y=-0.12, font=dict(size=10)),
                              annotations=[dict(text="today's<br>mix", x=0.5, y=0.5, showarrow=False, font=dict(size=16))])
            show(fig)
        with b:
            table(alloc_df.assign(Allocation=alloc_df["Allocation"].map(lambda x: f"{x:.1f}%")))
            st.markdown("**What these categories mean**")
            st.caption("The percentages are model allocations, not instructions to buy a specific product. Check each fund's documents, fees, liquidity and eligibility before making a real decision.")
            st.markdown("- **Growth:** diversified equity-oriented funds; higher ups and downs.\n"
                        "- **Income:** income funds and, where eligible, Sukuk.\n"
                        "- **Capital preservation:** lower-volatility instruments; not risk-free and not guaranteed.")

    with tabs[1]:
        proj = build_monthly_projection(cfg.saved, projected_monthly, months, expected_return, inflows)
        cost_path = [cfg.cost * (1 + cfg.infl) ** (m / 12) for m in proj["Month"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=proj["Month"], y=proj["Projected balance"], mode="lines", name="Projected balance",
                                 line=dict(color=TEAL, width=3), fill="tozeroy", fillcolor="rgba(23,107,89,.10)"))
        fig.add_trace(go.Scatter(x=proj["Month"], y=cost_path, mode="lines", name="Goal price (rising)",
                                 line=dict(color=GOLD, width=3, dash="dash")))
        for m_, amt in inflows.items():
            fig.add_vline(x=m_, line_dash="dot", line_color=SLATE, annotation_text=f"Committee {money(amt)}")
        fig.update_layout(xaxis_title="Months from today", yaxis_title="PKR", title="Savings catching up with a rising price")
        show(fig, 380)
        final_bal = float(proj["Projected balance"].iloc[-1])
        st.caption(f"Projected balance at the goal date: {money(final_bal)} versus a goal price of {money(future_goal)}. "
                   "Uses the average return along the glide path.")

    with tabs[2]:
        sim = simulate(cfg, projected_monthly)
        terminal = sim["final"].copy()
        for m_, amt in inflows.items():
            terminal += amt * sim["S"][:, m_ - 1]
        prob = float(np.mean(terminal >= sim["cost"]))
        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("Estimated chance of reaching your goal", f"{prob * 100:.0f}%")
            st.caption("1,000 simulated market paths following the glide path, including your other funding sources.")
        with m2:
            fig = px.histogram(x=terminal, nbins=35, labels={"x": "Simulated value at goal date", "y": "Simulations"},
                               color_discrete_sequence=[C_INCOME])
            fig.add_vline(x=float(np.median(sim["cost"])), line_dash="dash", line_color=GOLD, annotation_text="Typical goal cost")
            fig.update_layout(showlegend=False, yaxis_title="Simulations")
            show(fig, 280)
        if prob < 0.80:
            long_sim = simulate(cfg, projected_monthly, extra=48)
            added = sum((amt * long_sim["S"][:, m_ - 1] for m_, amt in inflows.items()), 0.0)
            fix = rescue_options(cfg, {**long_sim, "W0": long_sim["W0"] + added, "final": long_sim["final"] + added,
                                       "score": float(np.mean(long_sim["final"] + added >= long_sim["cost"]))},
                                 projected_monthly, 0.80)
            st.markdown("**Three ways to reach an 80% chance**")
            o = st.columns(3)
            o[0].markdown(card("Save more", f"Total monthly funding of about <b>{money(fix['save_more'])}</b>."), unsafe_allow_html=True)
            later = f"Move the date by <b>{fix['delay']} months</b>." if fix["delay"] is not None else "A delay of up to 4 years is not enough on its own."
            o[1].markdown(card("Allow more time", later), unsafe_allow_html=True)
            o[2].markdown(card("Adjust the target", f"Aim for about <b>{min(fix['lower_factor'], 1) * 100:.0f}%</b> of the original goal."), unsafe_allow_html=True)

    with tabs[3]:
        if gap > 0:
            lower_goal = future_goal * 0.90
            lower_monthly = monthly_payment_general(lower_goal, months, expected_return, cfg.saved, inflows)
            ext_months = months + 12
            ext_goal = future_value(cfg.cost, cfg.infl, ext_months / 12)
            ext_monthly = monthly_payment_general(ext_goal, ext_months, expected_return, cfg.saved, inflows)
            o = st.columns(3)
            o[0].markdown(card("Increase monthly funding", f"Target about <b>{money(user_required)}</b> from you each month, after family contributions."), unsafe_allow_html=True)
            o[1].markdown(card("Reduce or phase the goal", f"A 10% lower target needs about <b>{money(max(0, lower_monthly - family_monthly))}</b> from you each month."), unsafe_allow_html=True)
            o[2].markdown(card("Extend by 12 months", f"New requirement about <b>{money(max(0, ext_monthly - family_monthly))}</b> from you each month, after the higher future price."), unsafe_allow_html=True)
            fig = go.Figure(go.Bar(x=["Your plan now", "Increase saving", "10% lower goal", "12 months later"],
                                   y=[cfg.monthly, user_required, max(0, lower_monthly - family_monthly), max(0, ext_monthly - family_monthly)],
                                   marker_color=[SLATE, TEAL, TEAL, TEAL]))
            fig.update_layout(title="Monthly amount from you under each option", yaxis_title="PKR per month")
            show(fig, 300)
        else:
            st.success(f"Your projected funding exceeds the base-case requirement by about {money(surplus)} per month. "
                       "You could keep it as a buffer, reduce contributions, or review whether the goal date still fits.")

    with tabs[4]:
        other_free = max(0, monthly_income - monthly_expenses - current_debt - cfg.monthly)
        fig = go.Figure(go.Pie(labels=["Essential expenses", "Debt payments", "Goal saving", "Left over"],
                               values=[monthly_expenses, current_debt, cfg.monthly, other_free], hole=0.55,
                               marker=dict(colors=[SLATE, RED, TEAL, "#c9d8d3"])))
        fig.update_layout(title="Where your monthly income goes")
        c1, c2 = st.columns([3, 2])
        with c1:
            show(fig, 320)
        with c2:
            ratio = cfg.monthly / monthly_income * 100 if monthly_income else 0
            st.metric("Goal saving as share of income", f"{ratio:.1f}%")
            st.metric("Cash left after essentials and debt", money(free_cash))
            st.caption("A savings share above your free cash flow means the plan needs a budget review.")

# PAGE: LIVE GOAL PRICE
# =====================================================================

def page_price() -> None:
    hero("GOAL UPDATE", "Update your goal price",
         "Update the estimated cost and see how it changes your monthly savings target.")

    c1, c2 = st.columns(2)
    event = c1.selectbox("What just happened?", [
        "Government announced a new Hajj package", "Gold rate jumped", "School or university fee increased",
        "Wedding hall booking price rose", "Building material prices rose", "Other price change"], key="lp_event")
    new_price = c2.number_input("New price today (PKR)", min_value=1000, max_value=1_000_000_000, step=10_000,
                                value=int(cfg.cost * 1.10), key=f"lp_new_{int(cfg.cost)}")
    new_cfg = GoalConfig(**{**cfg.__dict__, "cost": float(new_price)})
    extra = new_cfg.needed_monthly - cfg.needed_monthly

    m = st.columns(4)
    m[0].metric("New price on goal date", money(new_cfg.future_cost), money(new_cfg.future_cost - cfg.future_cost), delta_color="inverse")
    m[1].metric("Monthly saving before", money(cfg.needed_monthly))
    m[2].metric("Monthly saving after", money(new_cfg.needed_monthly), money(extra), delta_color="inverse")
    m[3].metric("Price change", f"{(new_price / cfg.cost - 1) * 100:+.1f}%")
    if extra > 0:
        warn(f"<b>Price alert:</b> {event}. Your plan now needs <b>{money(extra)} more every month</b> to stay on track.")
    elif extra < 0:
        info(f"<b>Price alert:</b> {event}. Good news: you need <b>{money(-extra)} less</b> each month.")
    st.button("Apply this update to my plan", on_click=set_goal_cost, args=(int(new_price),), type="primary", key="lp_apply")

    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=["Before", "After"], y=[cfg.needed_monthly, new_cfg.needed_monthly], marker_color=[TEAL, GOLD],
                               text=[money(cfg.needed_monthly), money(new_cfg.needed_monthly)], textposition="outside"))
        fig.update_layout(title="Monthly saving needed", yaxis_title="PKR")
        show(fig, 320)
    with b:
        rises = np.arange(0, 41, 2)
        ys = [GoalConfig(**{**cfg.__dict__, "cost": cfg.cost * (1 + p / 100)}).needed_monthly for p in rises]
        fig = go.Figure(go.Scatter(x=rises, y=ys, mode="lines+markers", line=dict(color=C_INCOME)))
        fig.add_vline(x=(new_price / cfg.cost - 1) * 100, line_dash="dot", line_color=GOLD, annotation_text="this update")
        fig.update_layout(title="What if the price rises even more?", xaxis_title="Price rise (%)", yaxis_title="Monthly saving (PKR)")
        show(fig, 320)

    st.subheader("One 'average inflation' number is not enough")
    st.caption("Edit the yearly price rise for each kind of expense. The chart shows what a Rs1,000,000 item would cost by your goal date.")
    default = pd.DataFrame({"Expense": ["General CPI (Nov 2026)", "Wedding costs", "Hajj package", "University tuition", "Housing"],
                            "Price rise per year (%)": [9.7, 12.0, 7.0, 11.0, 10.0]})
    df = editor(default, "lp_infl", num_rows="dynamic", hide_index=True)
    df = df.dropna()
    if len(df):
        vals = [future_value(1_000_000, float(r_) / 100, cfg.years) for r_ in df["Price rise per year (%)"]]
        fig = go.Figure(go.Bar(x=df["Expense"], y=vals, marker_color=TEAL, text=[money(v) for v in vals], textposition="outside"))
        fig.update_layout(title=f"A Rs1,000,000 item in {cfg.years:g} years", yaxis_title="PKR")
        show(fig, 330)

    st.subheader("Price signals the live version would follow")
    st.caption("Demo values taken from the report. A real version would read them from verified data feeds.")
    feed = pd.DataFrame({
        "Signal": ["Hajj 2027 government package", "Inflation (Nov 2026)", "6-month T-bill (25 Nov 2026 auction)", "12-month T-bill (25 Nov 2026 auction)"],
        "Value": ["Rs1.2 to 1.3 million", "9.7%", "about 12.3%", "about 12.5%"],
        "Used for": ["Hajj goal price", "Real Money Meter", "Safe-bucket return", "Safe-bucket return"],
    })
    table(feed)


# =====================================================================
# PAGE: DEADLINE SHIELD
# =====================================================================

def milestones(c: GoalConfig, due: int) -> Tuple[int, int]:
    """Months from today when the bucket is mostly safe (>=55%) and fully safe (>=99%)."""
    t_major, t_full = due, due
    for t in range(due):
        safe = _mix_tuple(c.style, due - t, c.risk, c.fixed)[2]
        if safe >= 0.55 and t_major == due:
            t_major = t
        if safe >= 0.99:
            t_full = t
            break
    return t_major, t_full


def page_shield() -> None:
    hero("PROTECT YOUR SAVINGS", "Make your plan safer over time",
         "The suggested mix becomes more cautious as your goal date gets closer.")
    N = cfg.months
    t = np.arange(0, N + 1)
    wts = np.array([_mix_tuple(cfg.style, max(N - tt, 0), cfg.risk, cfg.fixed) for tt in t]) * 100
    names = [ASSET_LABELS[k] for k in ASSET_KEYS]
    fig = go.Figure()
    for i, col in enumerate([C_GROWTH, C_INCOME, C_SAFE]):
        fig.add_trace(go.Scatter(x=t, y=wts[:, i], name=names[i], stackgroup="one", line=dict(width=0.5, color=col)))
    fig.update_layout(title=f"Glide path for a {'Fixed' if cfg.fixed else 'Flexible'} {cfg.name} goal", xaxis_title="Months from today (goal date on the right)",
                      yaxis_title="Share of your money (%)", yaxis_range=[0, 100])
    show(fig, 380)

    a, b = st.columns(2)
    with a:
        fx = np.array([_mix_tuple(cfg.style, max(N - tt, 0), cfg.risk, True)[0] for tt in t]) * 100
        fl = np.array([_mix_tuple(cfg.style, max(N - tt, 0), cfg.risk, False)[0] for tt in t]) * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=fx, name="Fixed date", line=dict(color=RED, width=3)))
        fig.add_trace(go.Scatter(x=t, y=fl, name="Flexible date", line=dict(color=TEAL, width=3, dash="dash")))
        fig.update_layout(title="Growth share: fixed vs flexible", xaxis_title="Months from today", yaxis_title="Growth (%)")
        show(fig, 320)
    with b:
        now = cfg.mix()
        fig = go.Figure(go.Pie(labels=names, values=[now[k] * 100 for k in ASSET_KEYS], hole=0.55,
                               marker=dict(colors=[C_GROWTH, C_INCOME, C_SAFE])))
        fig.update_layout(title="Where your money goes today")
        show(fig, 320)

    st.subheader("What the Shield is worth: a crash test")
    st.caption("A 40% fall in growth assets is applied in one month. Compare the glide path with holding today's mix or staying all in growth.")
    crash_at = st.slider("Crash hits at (% of the way to the goal)", 10, 95, 85, key="sh_crash")
    rows, bars = [], []
    for name in [STRATEGY_GLIDE, "Start mix held constant", "All growth"]:
        s = simulate(cfg, cfg.monthly, scenario="crash", crash_pct=crash_at, strategy=name)
        ratio = s["final"] / s["cost"]
        rows.append({"Strategy": name, "Chance of reaching goal": f"{s['score'] * 100:.0f}%",
                     "Typical value / goal": f"{np.median(ratio) * 100:.0f}%", "Bad case (worst 10%) / goal": f"{np.percentile(ratio, 10) * 100:.0f}%"})
        bars.append((name, np.percentile(ratio, 10) * 100))
    table(pd.DataFrame(rows))
    fig = go.Figure(go.Bar(x=[b_[0] for b_ in bars], y=[b_[1] for b_ in bars], marker_color=[TEAL, SLATE, RED],
                           text=[f"{b_[1]:.0f}%" for b_ in bars], textposition="outside"))
    fig.update_layout(title="Bad-case outcome as a share of the goal (higher is better)", yaxis_title="% of goal")
    show(fig, 300)

    st.subheader("The glide path table")
    gdf = pd.DataFrame(GLIDE_PATH, columns=["Years left (from)", "Growth", "Income", "Safe"])
    gdf.insert(0, "Time to goal", GLIDE_LABELS)
    for col in ["Growth", "Income", "Safe"]:
        gdf[col] = (gdf[col] * 100).map(lambda x: f"{x:.0f}%")
    table(gdf.drop(columns=["Years left (from)"]))
    st.caption("Fixed goals use the table as written. Flexible goals keep a 9-month longer growth runway. "
               f"Your risk setting ({cfg.risk}) also caps growth at {RISK_GROWTH_CAP[cfg.risk] * 100:.0f}%.")

    st.subheader("Goals with more than one payment")
    multi = st.checkbox("My goal is paid in two instalments (like Hajj)", value=cfg.name.startswith("Hajj"), key="sh_multi")
    if multi:
        share = st.slider("Share of the cost in the first instalment (%)", 10, 90, 50, 5, key="sh_share")
        due1 = st.slider("First instalment due in month", 1, max(N - 1, 2), max(N // 2, 1), key="sh_due1")
        buckets = [("Instalment 1", share / 100, due1), ("Instalment 2", 1 - share / 100, N)]
        fig, rows = go.Figure(), []
        for i, (name, sh, due) in enumerate(buckets):
            amt = sh * future_value(cfg.cost, cfg.infl, due / 12)
            t_major, t_full = milestones(cfg, due)
            rows.append({"Safe bucket": name, "Amount needed": money(amt), "Due in month": due,
                         "Mostly safe from month": t_major, "Fully safe from month": t_full if t_full < due else "not fully safe"})
            for label, length, colr in [("Growing", t_major, C_GROWTH), ("Mostly safe", t_full - t_major, C_INCOME), ("100% safe", due - t_full, C_SAFE)]:
                fig.add_trace(go.Bar(y=[name], x=[max(length, 0)], orientation="h", marker_color=colr, name=label, showlegend=i == 0))
        fig.update_layout(barmode="stack", title="Each payment gets its own safe bucket", xaxis_title="Months from today")
        show(fig, 260)
        table(pd.DataFrame(rows))
        st.caption("A crash near the first payment cannot hurt the second, because each bucket follows its own date.")


# =====================================================================
# PAGE: KAMETI BRIDGE
# =====================================================================

def page_kameti() -> None:
    hero("SAVING OPTIONS", "Include your committee payout",
         "Add the amount you expect to receive from your committee. It will be included in your savings plan.")
    N = cfg.months
    default = pd.DataFrame({"Committee": ["Family kameti"], "Monthly instalment (PKR)": [15_000],
                            "Members": [20], "Your payout month": [12]})
    st.caption("Add one row per committee. Payout = instalment x members.")
    df = editor(default, "kameti_df", num_rows="dynamic", hide_index=True)
    inflows: Dict[int, float] = {}
    rows = []
    for _, row in df.iterrows():
        try:
            inst, mem, pm = float(row["Monthly instalment (PKR)"]), int(row["Members"]), int(row["Your payout month"])
        except (TypeError, ValueError):
            continue
        if np.isnan(inst) or mem <= 0 or pm <= 0:
            continue
        payout = inst * mem
        rows.append(dict(name=str(row["Committee"]), inst=inst, mem=mem, pm=pm, payout=payout))
        if pm <= N:
            inflows[pm] = inflows.get(pm, 0.0) + payout

    ret = cfg.path_return
    without = cfg.needed_monthly
    with_k = monthly_payment_general(cfg.future_cost, N, ret, cfg.saved, inflows)
    m = st.columns(3)
    m[0].metric("Monthly saving without kameti", money(without))
    m[1].metric("With your kameti payouts", money(with_k))
    m[2].metric("You save every month", money(without - with_k))

    x = list(range(N + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=build_monthly_projection(cfg.saved, without, N, ret)["Projected balance"], name="Without kameti payout",
                             line=dict(color=SLATE, width=3)))
    fig.add_trace(go.Scatter(x=x, y=build_monthly_projection(cfg.saved, with_k, N, ret, inflows)["Projected balance"], name="With kameti payout",
                             line=dict(color=TEAL, width=3)))
    for pm, amt in inflows.items():
        fig.add_vline(x=pm, line_dash="dot", line_color=GOLD, annotation_text=f"Payout {money(amt)}")
    fig.update_layout(title="Balance with and without the payout (both reach the same goal)", xaxis_title="Months from today", yaxis_title="PKR")
    show(fig, 360)

    if rows:
        st.subheader("Your committees")
        tbl = []
        for r_ in rows:
            paid = r_["inst"] * min(r_["pm"], r_["mem"])
            advance = r_["payout"] - paid
            tbl.append({"Committee": r_["name"], "Instalment": money(r_["inst"]), "Payout": money(r_["payout"]),
                        "Payout month": r_["pm"], "Paid in by then": money(paid),
                        "Position": "Early (interest-free advance)" if r_["pm"] < r_["mem"] else "Late (you save first)",
                        "Advance vs paid-in": money(advance)})
        table(pd.DataFrame(tbl))
        first = min(inflows) if inflows else None
        if first:
            w = _mix_tuple(cfg.style, max(N - first, 1), cfg.risk, cfg.fixed)
            a, b = st.columns([2, 3])
            with a:
                fig = go.Figure(go.Pie(labels=[ASSET_LABELS[k] for k in ASSET_KEYS], values=[v * 100 for v in w], hole=0.55,
                                       marker=dict(colors=[C_GROWTH, C_INCOME, C_SAFE])))
                fig.update_layout(title=f"Suggested use of the month-{first} payout")
                show(fig, 300)
            with b:
                st.markdown("**Suggested use of your payout**")
                st.write(f"When {money(inflows[first])} arrives in month {first}, {N - first} months remain. The plan would invest it "
                         f"{w[0] * 100:.0f}% in growth, {w[1] * 100:.0f}% in income and {w[2] * 100:.0f}% in safe assets, "
                         "following the same glide path as the rest of your money.")
                st.caption("You keep paying your committee instalments as usual. Kameti Bridge only counts the payout as money coming in.")
    st.markdown('<span class="chip gold">Phase 2</span> <b>Kameti Record:</b> a verified history of finished committees that could help build '
                "a credit record. Legal advice will be taken first.", unsafe_allow_html=True)


# =====================================================================
# PAGE: INCOME RHYTHM
# =====================================================================

def page_rhythm() -> None:
    hero("SAVING OPTIONS", "Plan around changing income",
         "If your income changes from month to month, add the extra amounts you expect to save during the year.")
    default = pd.DataFrame({
        "Boost day": ["Eid-ul-Fitr bonus", "Eid-ul-Adha sale", "Harvest sale", "Remittance day"],
        "Month": ["Mar", "Jun", "Oct", "Dec"],
        "Expected income (PKR)": [80_000, 100_000, 150_000, 60_000],
        "Share to save (%)": [25, 25, 20, 30],
    })
    df = editor(default, "rhythm_df", num_rows="dynamic", hide_index=True,
                column_config={"Month": st.column_config.SelectboxColumn("Month", options=MONTH_NAMES, required=True)})
    boosts = np.zeros(12)
    reminders = []
    for _, row in df.iterrows():
        try:
            amt = float(row["Expected income (PKR)"]) * float(row["Share to save (%)"]) / 100
            boosts[MONTH_NAMES.index(row["Month"])] += amt
            reminders.append((row["Boost day"], row["Month"], amt))
        except (ValueError, TypeError):
            continue
    need_year = cfg.needed_monthly * 12
    auto_base = max((need_year - boosts.sum()) / 12, 0)
    mode = st.radio("Base amount", ["Set it for me", "I will choose"], horizontal=True, key="rh_mode")
    if mode == "Set it for me":
        base = auto_base
    else:
        base = st.slider("Base saving every month (PKR)", 0, int(max(cfg.needed_monthly * 1.5, 10_000)), int(auto_base), 500, key="rh_base")
    year_total = base * 12 + boosts.sum()
    gap = year_total - need_year
    m = st.columns(4)
    m[0].metric("Needed per year", money(need_year))
    m[1].metric("Base every month", money(base))
    m[2].metric("From boost days", money(boosts.sum()))
    m[3].metric("Surplus / gap", money(gap), "on track" if gap >= -1 else "short", delta_color="normal" if gap >= -1 else "inverse")

    fig = go.Figure()
    fig.add_trace(go.Bar(x=MONTH_NAMES, y=[base] * 12, name="Base amount", marker_color=C_INCOME))
    fig.add_trace(go.Bar(x=MONTH_NAMES, y=boosts, name="Boost-day saving", marker_color=C_GROWTH))
    fig.add_hline(y=cfg.needed_monthly, line_dash="dash", line_color=RED, annotation_text="Plain monthly amount")
    fig.update_layout(barmode="stack", title="Your saving year", yaxis_title="PKR")
    show(fig, 360)
    st.markdown("**Reminders the app would send**")
    for name, mon, amt in reminders:
        st.write(f"On **{name}** ({mon}): save **{money(amt)}**")
    st.caption(f"Compared with saving {money(cfg.needed_monthly)} every month, the base amount is "
               f"{money(cfg.needed_monthly - base)} lower, which suits slow months.")


# =====================================================================
# PAGE: FAMILY GOAL POOL
# =====================================================================

def page_family() -> None:
    hero("SAVING OPTIONS", "Plan shared family contributions",
         "Relatives at home and abroad add money to one goal, and each person's share is visible. A natural fit for remittance families.")
    st.markdown('<span class="chip gold">Premium: Rs199 / month</span>', unsafe_allow_html=True)
    default = pd.DataFrame({
        "Name": ["Imran", "Hira", "Father", "Uncle"],
        "Where": ["Dubai", "Lahore", "Faisalabad", "Riyadh"],
        "Monthly pledge (PKR)": [20_000, 15_000, 10_000, 5_000],
        "Paid so far (PKR)": [120_000, 45_000, 30_000, 0],
    })
    df = editor(default, "family_df", num_rows="dynamic", hide_index=True)
    df = df.dropna(subset=["Name"]).fillna(0)
    pledge = float(df["Monthly pledge (PKR)"].sum())
    paid = float(df["Paid so far (PKR)"].sum())
    need = cfg.needed_monthly
    m = st.columns(4)
    m[0].metric("Goal price on goal date", money(cfg.future_cost))
    m[1].metric("Paid so far", money(paid), f"{paid / cfg.future_cost * 100:.1f}% of goal", delta_color="off")
    m[2].metric("Monthly pledges", money(pledge))
    m[3].metric("Pledges cover the plan", f"{pledge / need * 100:.0f}%" if need > 0 else "n/a")
    st.progress(float(min(paid / cfg.future_cost, 1.0)) if cfg.future_cost > 0 else 0.0, text=f"{paid / cfg.future_cost * 100:.1f}% of the goal collected" if cfg.future_cost > 0 else "Goal amount unavailable")

    a, b = st.columns(2)
    with a:
        vals = df["Paid so far (PKR)"] if paid > 0 else df["Monthly pledge (PKR)"]
        fig = go.Figure(go.Pie(labels=df["Name"], values=vals, hole=0.5))
        fig.update_layout(title="Each person's share")
        show(fig, 320)
    with b:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df["Name"], y=df["Paid so far (PKR)"], name="Paid so far", marker_color=TEAL))
        fig.add_trace(go.Bar(x=df["Name"], y=df["Monthly pledge (PKR)"] * 12, name="Pledged for one year", marker_color=C_GROWTH))
        fig.update_layout(barmode="group", title="Who has paid what", yaxis_title="PKR")
        show(fig, 320)
    by_place = df.groupby("Where", as_index=False)["Monthly pledge (PKR)"].sum()
    if len(by_place) > 1:
        fig = go.Figure(go.Bar(x=by_place["Monthly pledge (PKR)"], y=by_place["Where"], orientation="h", marker_color=SLATE))
        fig.update_layout(title="Monthly pledges by where the person lives", xaxis_title="PKR per month")
        show(fig, 260)
    if pledge < need:
        n = max(len(df), 1)
        warn(f"Pledges are {money(need - pledge)} a month short of the plan. If all {n} people add {money((need - pledge) / n)} each, the goal is covered.")
    else:
        st.success("Monthly pledges cover the plan.")


# =====================================================================
# PAGE: CONFIDENCE SCORE & RESCUE
# =====================================================================

def page_zakat() -> None:
    hero("ZAKAT", "Zakat calculator",
         "Tools for Shariah-conscious users: a zakat estimator, income purification, and what the Islamic option changes in your plan.")
    tab1, tab2, tab3 = st.tabs(["Zakat estimator", "Purification", "Shariah vs conventional"])

    with tab1:
        st.caption("A calculator aid, not a religious ruling. Enter eligible assets and short-term deductible liabilities based on guidance applicable to your circumstances. Ask a qualified scholar about your situation.")
        c1, c2 = st.columns(2)
        with c1:
            cash = st.number_input("Cash and bank balances (PKR)", 0, 10**10, 300_000, 10_000, key="z_cash")
            gold = st.number_input("Gold and silver, market value (PKR)", 0, 10**10, 0, 10_000, key="z_gold")
            invest = st.number_input("Investments and fund units (PKR)", 0, 10**10, int(cfg.saved), 10_000, key="z_inv")
        with c2:
            stock = st.number_input("Business inventory (PKR)", 0, 10**10, 0, 10_000, key="z_stock")
            recv = st.number_input("Money owed to you that you expect to receive (PKR)", 0, 10**10, 0, 10_000, key="z_recv")
            debts = st.number_input("Debts due now (PKR)", 0, 10**10, 0, 10_000, key="z_debt")
        nisab = st.number_input("Nisab threshold (PKR)", 0, 10**10, 500_000, 10_000, key="z_nisab",
                                help="Placeholder. Enter the current nisab value from your scholar or the official zakat authority.")
        net = max(cash + gold + invest + stock + recv - debts, 0)
        due = 0.025 * net if net >= nisab else 0.0
        m = st.columns(3)
        m[0].metric("Net zakatable wealth", money(net))
        m[1].metric("Above nisab?", "Yes" if net >= nisab else "No")
        m[2].metric("Zakat due (2.5%)", money(due))
        fig = go.Figure(go.Pie(labels=["Cash", "Gold and silver", "Investments", "Inventory", "Receivables"],
                               values=[cash, gold, invest, stock, recv], hole=0.5))
        fig.update_layout(title="What your zakatable wealth is made of")
        show(fig, 300)
        st.caption("Zakat is generally due once your wealth stays above nisab for one lunar year. Goal savings you hold can count as part of that wealth.")

    with tab2:
        st.caption("If a fund's income includes a small non-compliant part, that part is normally given away (purified).")
        income = st.number_input("Dividend or profit received (PKR)", 0, 10**10, 50_000, 1_000, key="pu_inc")
        pct = st.slider("Non-compliant share of income (%)", 0.0, 10.0, 2.0, 0.1, key="pu_pct")
        pure = income * pct / 100
        m = st.columns(2)
        m[0].metric("Amount to give away (purify)", money(pure))
        m[1].metric("Income you keep", money(income - pure))
        st.caption("The percentage would be published by the fund and confirmed by the Shariah adviser.")

    with tab3:
        rows = []
        for sty in ["Conventional", "Shariah-compliant", "Blended"]:
            c2_ = GoalConfig(**{**cfg.__dict__, "style": sty})
            rows.append({"Approach": sty, "Average return": f"{c2_.path_return * 100:.2f}%", "Monthly saving needed": money(c2_.needed_monthly)})
        table(pd.DataFrame(rows))
        conv, isl = DEFAULT_RETURNS["Conventional"], DEFAULT_RETURNS["Shariah-compliant"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=["Growth", "Income", "Safe"], y=[conv[k] * 100 for k in ASSET_KEYS], name="Conventional", marker_color=SLATE))
        fig.add_trace(go.Bar(x=["Growth", "Income", "Safe"], y=[isl[k] * 100 for k in ASSET_KEYS], name="Shariah-compliant", marker_color=TEAL))
        fig.update_layout(barmode="group", title="Illustrative return assumptions", yaxis_title="% a year")
        show(fig, 320)
        st.markdown("**How Shariah screening usually works (the independent adviser sets the exact limits)**")
        st.markdown("1. **Business activity screen:** no interest-based banking, alcohol, gambling or similar activities.\n"
                    "2. **Financial ratio screens:** limits on interest-bearing debt and interest income compared with assets or market value.\n"
                    "3. **Income purification:** any small non-compliant income is given away.\n"
                    "4. **Ongoing review:** a Shariah board checks products regularly and the app shows the certificate.")


# =====================================================================
# PAGE: MY PROGRESS
# =====================================================================

def page_progress() -> None:
    hero("YOUR PLAN", "Track your progress", "See how your savings compare with your target and what to do next.")
    N = cfg.months
    need = cfg.needed_monthly
    expected_curve = build_monthly_projection(cfg.saved, need, N, cfg.path_return)["Projected balance"]
    done = st.slider("Months saved so far", 0, N, min(6, N), key="pg_done")
    expected = float(expected_curve.iloc[done])
    saved = st.number_input("Total saved so far (PKR)", min_value=0, step=5_000, value=int(expected), key=f"pg_saved_{done}_{int(need)}")
    streak = st.slider("Months paid on time in a row", 0, max(done, 1), min(done, 6), key="pg_streak")
    gap = expected - saved
    m = st.columns(3)
    m[0].metric("Expected by now", money(expected))
    m[1].metric("Your savings", money(saved), money(saved - expected))
    m[2].metric("Progress to goal", f"{saved / cfg.future_cost * 100:.1f}%")

    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=min(saved / cfg.future_cost * 100, 100), number={"suffix": "%"},
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=TEAL))))
        fig.update_layout(title="Goal progress")
        show(fig, 280)
    with b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(N + 1)), y=expected_curve, name="Plan", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=[done], y=[saved], mode="markers", name="You", marker=dict(size=14, color=GOLD)))
        fig.update_layout(title="You vs the plan", xaxis_title="Months", yaxis_title="PKR")
        show(fig, 280)
    if gap > 1:
        warn(f"You are {money(gap)} behind. Rescue idea: add {money(gap / 3)} a month for the next 3 months.")
    else:
        st.success(f"You are {money(-gap)} ahead of plan. Well done!")

    badges = [("First step", saved > 0), ("Rs100k club", saved >= 100_000), ("3-month streak", streak >= 3),
              ("6-month streak", streak >= 6), ("Halfway there", saved >= cfg.future_cost / 2), ("Goal hero", saved >= cfg.future_cost)]
    st.markdown("**Badges**")
    st.markdown("".join(f'<span class="chip {"on" if ok else "off"}">{n}</span>' for n, ok in badges), unsafe_allow_html=True)


# =====================================================================
# PAGE: BUSINESS MODEL
# =====================================================================

def page_saving_options() -> None:
    choice = st.radio(
        "What would you like to add?",
        ["Committee payout", "Irregular income", "Family contributions"],
        horizontal=True,
    )
    if choice == "Committee payout":
        page_kameti()
    elif choice == "Irregular income":
        page_rhythm()
    else:
        page_family()


def page_goal_tools() -> None:
    tool = st.radio(
        "Choose a tool",
        ["Update goal price", "Protect your savings", "Add other savings"],
        horizontal=True,
    )
    if tool == "Update goal price":
        page_price()
    elif tool == "Protect your savings":
        page_shield()
    else:
        page_saving_options()


# PAGE: REPORTS
# =====================================================================

PLAN_KEYS = ["g_type", "g_name", "g_cost", "g_years", "g_fixed", "g_infl", "g_saved", "g_monthly", "g_style", "g_risk"]


def build_report() -> str:
    sim = simulate(cfg, cfg.monthly)
    mix = cfg.mix()
    facts = [("Goal", cfg.name), ("Target date", f"{goal_date:%B %Y}"), ("Price today", money(cfg.cost)),
             ("Estimated price on target date", money(cfg.future_cost)), ("Already saved", money(cfg.saved)),
             ("Your monthly saving", money(cfg.monthly)), ("Base-plan monthly saving", money(cfg.needed_monthly)),
             ("Monthly saving for an 80% chance", money(safer_monthly(cfg, 0.80))),
             ("Simulated chance of success", f"{sim['score'] * 100:.0f}%"), ("Investment preference", cfg.style),
             ("Risk comfort", cfg.risk), ("Today's mix", f"{mix['growth']:.0%} growth, {mix['income']:.0%} income, {mix['safe']:.0%} safe"),
             ("Assumed yearly price rise", f"{cfg.infl:.1%}")]
    body = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in facts)
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Sarmaya Guide plan</title><style>"
            "body{font-family:system-ui,Arial,sans-serif;max-width:720px;margin:40px auto;color:#0b1f33;padding:0 16px}"
            "h1{border-bottom:4px solid #0f766e;padding-bottom:8px}table{width:100%;border-collapse:collapse}"
            "th,td{text-align:left;padding:9px;border-bottom:1px solid #e2e8f0}small{color:#64748b}</style></head><body>"
            f"<h1>Sarmaya Guide: savings plan</h1><p>Prepared {today:%d %B %Y}</p><table>{body}</table>"
            "<p><small>Educational prototype. All returns, inflation and risk figures are illustrations, not guarantees "
            "or licensed investment advice.</small></p></body></html>")


def load_plan() -> None:
    file = st.session_state.get("plan_file")
    if file is None:
        return
    try:
        data = json.loads(file.getvalue())
        clean = {
            "g_type": data["g_type"], "g_name": str(data["g_name"])[:60], "g_cost": int(data["g_cost"]),
            "g_years": float(data["g_years"]), "g_fixed": data["g_fixed"], "g_infl": float(data["g_infl"]),
            "g_saved": int(data["g_saved"]), "g_monthly": int(data["g_monthly"]),
            "g_style": data["g_style"], "g_risk": data["g_risk"],
        }
        valid = (clean["g_type"] in GOAL_DEFAULTS and clean["g_risk"] in RISK_LEVELS
                 and clean["g_fixed"] in ("Fixed", "Flexible")
                 and clean["g_style"] in ("Conventional", "Shariah-compliant", "Blended")
                 and 1000 <= clean["g_cost"] <= 1_000_000_000 and 0.25 <= clean["g_years"] <= 20
                 and 0 <= clean["g_infl"] <= 25 and 0 <= clean["g_saved"] <= 1_000_000_000
                 and 0 <= clean["g_monthly"] <= 100_000_000)
        if not valid:
            raise ValueError("out of range")
    except (ValueError, KeyError, TypeError):
        st.session_state.load_msg = "That file is not a valid Sarmaya Guide plan."
        return
    st.session_state.update(clean)
    st.session_state.load_msg = "Plan restored."


def page_reports() -> None:
    contribution = cfg.needed_monthly
    schedule = build_monthly_projection(cfg.saved, contribution, cfg.months, cfg.path_return)
    schedule.insert(1, "Date", [f"{today + pd.DateOffset(months=int(m)):%b %Y}" for m in schedule["Month"]])
    schedule["Projected balance"] = schedule["Projected balance"].round(0).astype(int)
    a, b, c = st.columns(3)
    with a:
        with panel("report", "Plan report", "A one-page summary you can print or share"):
            st.download_button("Download report", build_report(), "sarmaya_plan.html", "text/html", icon=":material/description:", **WIDTH_KW)
    with b:
        with panel("schedule", "Savings schedule", "Month-by-month base plan, opens in Excel"):
            st.download_button("Download CSV", schedule.to_csv(index=False), "sarmaya_schedule.csv", "text/csv", icon=":material/table:", **WIDTH_KW)
    with c:
        with panel("save", "Save your goal", "Keep a copy and restore it later"):
            st.download_button("Save goal file", json.dumps({k: st.session_state[k] for k in PLAN_KEYS}, indent=2),
                               "sarmaya_goal.json", "application/json", icon=":material/save:", **WIDTH_KW)
    st.file_uploader("Restore a saved goal file", type="json", key="plan_file", on_change=load_plan)
    if "load_msg" in st.session_state:
        st.info(st.session_state.pop("load_msg"))
    st.markdown("### Schedule preview")
    table(schedule.assign(**{"Projected balance": schedule["Projected balance"].map(money)}))


# =====================================================================
# PAGE: ABOUT & PRICING
# =====================================================================

def page_about() -> None:
    hero("ABOUT", "How Sarmaya Guide works", "A goal-based robo-advisor concept for savers in Pakistan.")
    steps = [("1. Set a goal", "Choose what you are saving for, its price today and the date."),
             ("2. Get a plan", "See the future price, the monthly saving and a suggested mix."),
             ("3. Stay protected", "The mix moves to safer assets as the date gets closer."),
             ("4. Keep track", "Compare your savings with the plan and adjust when prices change.")]
    for col, (t, d) in zip(st.columns(4), steps):
        col.markdown(card(t, d), unsafe_allow_html=True)

    st.markdown("### Proposed plans")
    st.caption("Business model for this prototype. No payment is taken and every feature is open in the demo.")
    a, b = st.columns(2)
    a.markdown('<div class="card"><h4>Basic</h4><div class="price">Free</div><p>Goal plan, investment mix, '
               'simulation, progress tracking and zakat estimator.</p></div>', unsafe_allow_html=True)
    b.markdown('<div class="card"><h4>Premium</h4><div class="price">Rs199 / month</div><p>Family goal pool for '
               'shared contributions, including relatives abroad.</p></div>', unsafe_allow_html=True)

    st.markdown("### Assumptions")
    table(pd.DataFrame([{"Asset": ASSET_LABELS[k], "Conventional return": f"{DEFAULT_RETURNS['Conventional'][k]:.1%}",
                         "Shariah return": f"{DEFAULT_RETURNS['Shariah-compliant'][k]:.1%}",
                         "Yearly volatility": f"{ASSET_VOL[i]:.0%}"} for i, k in enumerate(ASSET_KEYS)]))

    st.markdown("### Common questions")
    with st.expander("Is my money invested through this app?"):
        st.write("No. This is an educational prototype. It does not hold money or place trades.")
    with st.expander("What does the chance of success mean?"):
        st.write("It is the share of 1,000 simulated market paths in which savings reach the goal price. It depends on the assumptions above.")
    with st.expander("Why does the mix change over time?"):
        st.write("A market fall close to your goal date leaves little time to recover, so the plan reduces growth assets as the date approaches.")


# ROUTER
# =====================================================================

PAGES = {
    "Overview": page_overview,
    "Plan your goal": page_plan,
    "Goal tools": page_goal_tools,
    "Progress": page_progress,
    "Zakat": page_zakat,
    "Reports": page_reports,
    "About & pricing": page_about,
}
PAGES[page]()

st.divider()
st.markdown('<div class="footer-note"><b>SARMAYA GUIDE</b> · Educational financial-planning prototype · Pakistan / PKR<br>'
            'Illustrative assumptions only. No live market connection, account aggregation, custody or trade execution. '
            'This platform does not provide licensed investment advice. Validate product details, fees, tax and Shariah status independently.</div>',
            unsafe_allow_html=True)
