"""
Sarmaya Guide - Plan the goal. Protect the date.
Goal-based robo-advisory prototype for Pakistan (FinTech Assignment 4).

Run locally:   streamlit run app.py
Deploy:        push app.py + requirements.txt to GitHub, then create the app on Streamlit Community Cloud.

Educational prototype only. It does not execute trades, hold client money, connect to live
market feeds or give licensed investment advice. All return, inflation, fee and risk numbers
are editable illustrations.
"""

from __future__ import annotations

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
    page_title="Sarmaya Guide | Goal-Based Robo-Advisor",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

TEAL, DEEP, GOLD, RED, SLATE = "#176b59", "#102c3b", "#d58b2b", "#c44d56", "#52798b"
C_GROWTH, C_INCOME, C_SAFE = "#e9a23b", "#2a9d8f", "#264653"

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: 'Segoe UI', 'DM Sans', Roboto, sans-serif; }
    .stApp { background: #f5f7fa; }
    .block-container { padding-top: 1.3rem; max-width: 1240px; }
    h1, h2, h3, h4 { color: #142b3b; }
    .hero {
        background: linear-gradient(115deg, #102c3b 0%, #174b4b 62%, #1b6657 100%);
        padding: 28px 34px; border-radius: 18px; color: white; margin-bottom: 18px;
        display: flex; gap: 22px; align-items: center;
    }
    .hero h1 { color: white; font-size: 2.05rem; margin: 0 0 6px 0; line-height: 1.15; }
    .hero p { color: #d9e9e5; margin: 0; font-size: 1rem; }
    .eyebrow { color: #9ed5bd; font-size: .75rem; font-weight: 700; letter-spacing: .13em; }
    .section-note { color: #647582; font-size: .92rem; }
    .metric-card {
        background: white; border: 1px solid #e4eaf0; border-radius: 14px;
        padding: 16px 18px; min-height: 104px; color: #142b3b;
    }
    .metric-label { color: #71808c; font-size: .78rem; font-weight: 600; }
    .metric-value { color: #142b3b; font-size: 1.55rem; font-weight: 800; margin-top: 5px; }
    .metric-sub { color: #788691; font-size: .75rem; margin-top: 2px; }
    .info-panel {
        background: #edf5f2; border-left: 4px solid #23836a;
        border-radius: 8px; padding: 13px 16px; color: #24483f; margin: 8px 0;
    }
    .warning-panel {
        background: #fff5e8; border-left: 4px solid #d58b2b;
        border-radius: 8px; padding: 13px 16px; color: #654a25; margin: 8px 0;
    }
    .card {
        background: white; border: 1px solid #e4eaf0; border-radius: 14px; padding: 14px 16px;
        height: 100%; color: #142b3b;
    }
    .card h4 { margin: 0 0 6px 0; color: #176b59; font-size: 1.02rem; }
    .card p { margin: 0; font-size: .9rem; color: #3c4d58; }
    .chip { display: inline-block; padding: 4px 12px; border-radius: 999px; margin: 3px 4px 3px 0;
            font-size: .85rem; font-weight: 600; }
    .chip.on { background: #176b59; color: white; }
    .chip.off { background: #e6ecef; color: #8a98a2; }
    .chip.gold { background: #f6dfb4; color: #5b3d08; }
    .small-muted { color: #74818c; font-size: .82rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4eaf0; padding: 14px; border-radius: 12px;
    }
    div[data-testid="stMetric"] * { color: #142b3b; }
    div.stButton > button[kind="primary"] {
        background: #176b59; border: 0; border-radius: 9px; font-weight: 700; min-height: 2.6rem;
    }
    [data-testid="stSidebar"] { background: #e9f1ee; }
    </style>
    """,
    unsafe_allow_html=True,
)

LOGO = (
    '<svg width="78" height="78" viewBox="0 0 100 100" style="flex:none">'
    '<circle cx="50" cy="50" r="46" fill="#fff" opacity=".14"/>'
    '<circle cx="50" cy="50" r="37" fill="none" stroke="#fff" stroke-width="4"/>'
    '<polygon points="50,15 61,50 39,50" fill="#fff"/>'
    '<polygon points="50,85 61,50 39,50" fill="#f2b134"/>'
    '<circle cx="50" cy="50" r="5" fill="#102c3b"/></svg>'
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
    )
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
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def info(text: str) -> None:
    st.markdown(f'<div class="info-panel">{text}</div>', unsafe_allow_html=True)


def warn(text: str) -> None:
    st.markdown(f'<div class="warning-panel">{text}</div>', unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="hero">{LOGO}<div><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{text}</p></div></div>',
        unsafe_allow_html=True,
    )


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

PERSONAS = {
    "Hira, 27 (salaried, Lahore)": dict(
        goal="Wedding", cost=1_500_000, years=3.0, infl=12.0, fixed="Fixed", saved=0, style="Conventional",
        risk="Moderate", monthly=55_000,
        story="Wedding in 3 years. Saves in a committee and keeps cash at home. Needs the real future cost and her committee payout counted."),
    "Haji Rashid, 52 (shopkeeper, Faisalabad)": dict(
        goal="Hajj / Umrah", cost=1_250_000, years=2.0, infl=7.0, fixed="Fixed", saved=0, style="Shariah-compliant",
        risk="Cautious", monthly=58_000,
        story="Wants to go for Hajj with his wife. Income is higher at Eid and lower in slow months. Two payment dates, Shariah-compliant options."),
    "Imran, 34 (works in Dubai)": dict(
        goal="Wedding", cost=1_500_000, years=2.5, infl=12.0, fixed="Fixed", saved=0, style="Conventional",
        risk="Balanced", monthly=63_000,
        story="Sends money home for his sister's wedding. Other relatives also contribute, so one shared goal is needed (monthly saving shown is the combined family amount)."),
}


def apply_goal_defaults() -> None:
    d = GOAL_DEFAULTS[st.session_state.g_type]
    st.session_state.g_cost = int(d["cost"])
    st.session_state.g_years = float(d["years"])
    st.session_state.g_infl = float(d["infl"])
    st.session_state.g_fixed = d["fixed"]


def load_persona(name: str) -> None:
    p = PERSONAS[name]
    st.session_state.g_type = p["goal"]
    st.session_state.g_cost = int(p["cost"])
    st.session_state.g_years = float(p["years"])
    st.session_state.g_infl = float(p["infl"])
    st.session_state.g_fixed = p["fixed"]
    st.session_state.g_saved = int(p["saved"])
    st.session_state.g_style = p["style"]
    st.session_state.g_risk = p["risk"]
    st.session_state.g_monthly = int(p["monthly"])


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


# =====================================================================
# SIDEBAR: NAVIGATION + YOUR GOAL
# =====================================================================

NAV_GROUPS = {
    "Start": ["Overview", "Plan your goal"],
    "Report features": ["Live Goal Price", "Deadline Shield", "Kameti Bridge", "Income Rhythm",
                        "Family Goal Pool", "Confidence & Rescue"],
    "Analysis tools": ["Strategy Lab", "Real Money & Fees", "Zakat & Shariah", "My Progress"],
    "Business and risk": ["Business Model", "Market & Competition", "Risks & Compliance"],
    "Learn": ["Strategy & Methodology", "Glossary", "About & Limitations"],
}
ALL_PAGES = [p for group in NAV_GROUPS.values() for p in group]
PAGE_ICONS = {
    "Overview": "🏠", "Plan your goal": "📋", "Live Goal Price": "📈", "Deadline Shield": "🛡️",
    "Kameti Bridge": "🤝", "Income Rhythm": "🌾", "Family Goal Pool": "👨‍👩‍👧", "Confidence & Rescue": "🎯",
    "Strategy Lab": "🧪", "Real Money & Fees": "💰", "Zakat & Shariah": "☪️", "My Progress": "🏅",
    "Business Model": "💼", "Market & Competition": "🌍", "Risks & Compliance": "⚖️",
    "Strategy & Methodology": "📐", "Glossary": "📖", "About & Limitations": "ℹ️",
}

with st.sidebar:
    st.markdown("## 🧭 SARMAYA GUIDE")
    st.caption("Plan the goal. Protect the date.")
    page = st.selectbox("Go to", ALL_PAGES, key="nav", format_func=lambda p: f"{PAGE_ICONS[p]}  {p}")
    st.divider()
    st.markdown("### Your goal")
    st.selectbox("What are you saving for?", list(GOAL_DEFAULTS), key="g_type", on_change=apply_goal_defaults)
    if st.session_state.g_type == "Other goal":
        st.text_input("Name your goal", key="g_name", placeholder="e.g. Master's degree")
    st.number_input("Estimated cost today (PKR)", min_value=1000, max_value=1_000_000_000, step=25_000, key="g_cost")
    st.slider("When will you need the money? (years)", 0.25, 20.0, step=0.25, key="g_years")
    st.radio("How flexible is the deadline?", ["Fixed", "Flexible"], horizontal=True, key="g_fixed",
             help="Fixed goals (a booked hall, a Hajj slot) move to safer assets earlier.")
    st.slider("Goal price rise per year (%)", 0.0, 25.0, step=0.5, key="g_infl",
              help="Goal prices rise at their own pace. Hajj, tuition and wedding costs may not follow general inflation.")
    st.number_input("Already saved for this goal (PKR)", min_value=0, max_value=1_000_000_000, step=10_000, key="g_saved")
    st.number_input("You can save each month (PKR)", min_value=0, max_value=100_000_000, step=1_000, key="g_monthly")
    st.selectbox("Investment approach", ["Conventional", "Shariah-compliant", "Blended"], key="g_style")
    st.selectbox("Comfort with ups and downs", RISK_LEVELS, key="g_risk")
    st.divider()
    st.caption("Prototype - Pakistan - PKR")
    st.caption("No money is held or invested by this demo. Illustrative numbers, not advice.")

cfg = GoalConfig(
    name=(st.session_state.g_name.strip() or "Other goal") if st.session_state.g_type == "Other goal" else st.session_state.g_type,
    cost=float(st.session_state.g_cost), years=float(st.session_state.g_years),
    fixed=st.session_state.g_fixed == "Fixed", saved=float(st.session_state.g_saved),
    infl=float(st.session_state.g_infl) / 100, style=st.session_state.g_style,
    risk=st.session_state.g_risk, monthly=float(st.session_state.g_monthly),
)
today = pd.Timestamp.today().normalize()
goal_date = today + pd.DateOffset(months=cfg.months)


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
    hero("SMARTER SAVING. CLEARER INVESTING.", "Make your money work towards a real-life goal.",
         "Sarmaya Guide turns a goal with a date, such as a wedding, Hajj or education, into a monthly plan that "
         "reprices itself, protects the deadline and tells you the chance of success in plain words.")

    c = st.columns(4)
    kpi(c[0], "SAVE AT HOME", "55%", "of people save at home; 37% in committees (SBP survey, 2021)")
    kpi(c[1], "SAVE IN A FINANCIAL ACCOUNT", "11.4%", "of adults (Global Findex 2025, via PIDE)")
    kpi(c[2], "INFLATION, NOV 2026", "9.7%", "up from 5.6% in Dec 2025")
    kpi(c[3], "HAJJ 2027 GOVT PACKAGE", "Rs1.2-1.3m", "over Rs300,000 more than five years ago")

    st.write("")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=["Cash or savings at home", "Committees (kameti)", "Financial account"],
                               y=[55, 37, 11.4], marker_color=[RED, GOLD, TEAL],
                               text=["55%", "37%", "11.4%"], textposition="outside"))
        fig.update_layout(title="How Pakistanis save (share of people)", yaxis_title="%", yaxis_range=[0, 70])
        show(fig, 320)
    with right:
        fig = go.Figure(go.Bar(x=["2023 (nearly 40%)", "Dec 2025", "Nov 2026"], y=[40, 5.6, 9.7],
                               marker_color=[RED, TEAL, GOLD], text=["~40%", "5.6%", "9.7%"], textposition="outside"))
        fig.update_layout(title="Inflation swings: one 'average' number is not enough", yaxis_title="% a year",
                          yaxis_range=[0, 48])
        show(fig, 320)
    st.caption("Sources: State Bank of Pakistan 2021 survey; PIDE Knowledge Brief 165; Dawn; Business Recorder (see the report's references).")

    st.subheader("The problem in one line")
    info("Pakistani families save for big goals with fixed dates, but nobody tells them what the goal will cost "
         "later, how much to save, or where to keep the money safely.")
    p = st.columns(3)
    p[0].markdown(card("1. Prices rise unevenly", "Hajj, tuition and weddings follow their own price paths, not one average inflation rate."), unsafe_allow_html=True)
    p[1].markdown(card("2. Saving is informal", "Cash at home loses value; committees pay no return and depend on trust."), unsafe_allow_html=True)
    p[2].markdown(card("3. Risk comes at the wrong time", "Risky assets can crash just before the money is needed. Safe assets are not used early enough."), unsafe_allow_html=True)

    st.subheader("Try a real-life user")
    st.caption("One click loads the user's goal into the whole app. Numbers are assumptions based on the report's personas.")
    cols = st.columns(3)
    for col, (name, p_) in zip(cols, PERSONAS.items()):
        with col:
            st.markdown(card(name, p_["story"]), unsafe_allow_html=True)
            st.button(f"Load this plan", key=f"persona_{name}", on_click=load_persona, args=(name,))

    st.subheader(f"Your goal now: {cfg.name}")
    sim = simulate(cfg, cfg.monthly)
    k = st.columns(4)
    kpi(k[0], "PRICE TODAY", money(cfg.cost), f"Goal date: {goal_date.strftime('%b %Y')}")
    kpi(k[1], "PRICE ON GOAL DATE", money(cfg.future_cost), f"+{(cfg.future_cost / cfg.cost - 1) * 100:.0f}% at {cfg.infl * 100:.1f}% a year")
    kpi(k[2], "YOU NEED TO SAVE", money(cfg.needed_monthly), "per month (average case)")
    kpi(k[3], "CONFIDENCE AT YOUR SAVING", f"{sim['score'] * 100:.0f}%", f"testing {money(cfg.monthly)} a month on 1,000 paths")

    st.subheader("What is inside the app")
    feats = [
        ("📋 Plan your goal", "Future cost, monthly saving, allocation, simulation and ways to close a gap."),
        ("📈 Live Goal Price", "Reprices the goal when a real price moves and shows the extra monthly amount."),
        ("🛡️ Deadline Shield", "Moves money to safer assets as the date nears; separate safe buckets for instalments."),
        ("🤝 Kameti Bridge", "Counts committee payouts as money coming in, so the monthly amount falls."),
        ("🌾 Income Rhythm", "Base amount plus 'boost days' for uneven earners (Eid, harvest, remittances)."),
        ("👨‍👩‍👧 Family Goal Pool", "Relatives at home and abroad fund one goal; see who paid what."),
        ("🎯 Confidence & Rescue", "Plain probability from 1,000 market paths and three exact fixes."),
        ("🧪 Strategy Lab", "Compares the glide path with other strategies and ranks what moves the score."),
        ("💰 Real Money & Fees", "Growth after inflation, fee drag and the cost of waiting."),
        ("☪️ Zakat & Shariah", "Zakat estimator, income purification and Shariah screening ideas."),
        ("🏅 My Progress", "On-track check, catch-up advice and badges."),
        ("💼 Business Model", "Unit economics, break-even users and fee sensitivity."),
        ("🌍 Market & Competition", "Market size and a feature comparison with existing options."),
        ("⚖️ Risks & Compliance", "Risk matrix, regulators and the compliance roadmap."),
    ]
    for i in range(0, len(feats), 4):
        cols = st.columns(4)
        for col, (t, d) in zip(cols, feats[i:i + 4]):
            col.markdown(card(t, d), unsafe_allow_html=True)
        st.write("")


# =====================================================================
# PAGE: PLAN YOUR GOAL
# =====================================================================

def page_plan() -> None:
    hero("GOAL PLANNER", f"Plan: {cfg.name}", "Everything below uses the goal you set in the sidebar. Change it any time.")

    st.subheader("1. Your financial situation")
    c1, c2, c3 = st.columns(3)
    with c1:
        monthly_income = st.number_input("Monthly take-home income (PKR)", 0, 100_000_000, 150_000, 5_000, key="p_income")
        monthly_expenses = st.number_input("Essential monthly expenses (PKR)", 0, 100_000_000, 90_000, 5_000, key="p_exp")
    with c2:
        current_debt = st.number_input("Monthly debt payments (PKR)", 0, 100_000_000, 0, 2_500, key="p_debt")
        age = st.number_input("Your age", 18, 100, 27, key="p_age")
    with c3:
        st.markdown("**Comfort with investment ups and downs**")
        st.write(f"{cfg.risk} (change it in the sidebar)")
        st.caption("Cautious = stability first. Moderate = limited ups and downs. Balanced = meaningful ups and downs "
                   "for growth. Growth-oriented = larger short-term losses for higher long-term potential.")

    st.subheader("2. Other sources of goal funding")
    e1, e2 = st.columns(2)
    with e1:
        committee_enabled = st.checkbox("I participate in a committee (kameti)", key="p_com")
        committee_payout, committee_month = 0.0, 0
        if committee_enabled:
            committee_payout = st.number_input("Expected committee payout (PKR)", 0, 100_000_000, 300_000, 10_000, key="p_comamt")
            committee_month = st.number_input("Payout arrives in which month?", 1, cfg.months, min(12, cfg.months), key="p_commonth")
    with e2:
        family_enabled = st.checkbox("Family members will contribute", key="p_fam")
        family_monthly = 0.0
        if family_enabled:
            family_monthly = st.number_input("Combined family contribution per month (PKR)", 0, 100_000_000, 5_000, 1_000, key="p_famamt")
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
    st.caption(f"The suggested saving works if returns match the average. For an 80% chance of reaching the goal, plan on about {money(safer_total)} a month (see 'Confidence & Rescue').")
    if gap <= 1:
        info(f"<b>Funding assessment: {affordability}.</b><br>Your planned funding is approximately sufficient under the base-case assumptions. Keep reviewing the plan as prices and returns change.")
    else:
        warn(f"<b>Funding assessment: {affordability}.</b><br>Your estimated monthly funding gap is <b>{money(gap)}</b>. See the 'Close the gap' tab.")

    tabs = st.tabs(["Allocation", "Projection", "Confidence", "Close the gap", "Budget", "Details and download"])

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
        prob, terminal = monte_carlo_success(future_goal, months, projected_monthly, cfg.saved, expected_return, RISK_VOL[cfg.risk])
        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("Quick estimate: chance of reaching goal", f"{prob * 100:.0f}%")
            st.caption("1,500 illustrative return paths with one blended volatility. For the full glide-path test with crashes "
                       "and rescue options, open 'Confidence & Rescue'.")
        with m2:
            fig = px.histogram(x=terminal, nbins=35, labels={"x": "Illustrative value at goal date", "y": "Simulations"},
                               color_discrete_sequence=["#4c9b83"])
            fig.add_vline(x=future_goal, line_dash="dash", line_color=GOLD, annotation_text="Goal cost")
            fig.update_layout(showlegend=False)
            show(fig, 280)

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

    with tabs[5]:
        rows = [{"Funding source": "Your monthly saving", "Amount per month": cfg.monthly},
                {"Funding source": "Family contributions", "Amount per month": family_monthly},
                {"Funding source": "Irregular-income boost (monthly equivalent)", "Amount per month": boost_monthly}]
        df = pd.DataFrame(rows)
        df["Amount per month"] = df["Amount per month"].map(money)
        table(df)
        if committee_enabled:
            st.caption(f"Committee payout included: {money(committee_payout)} in month {committee_month}. A committee is a funding "
                       "source, not an investment return, and its payout depends on the committee operating as agreed.")
        with st.expander("View calculation assumptions and methodology"):
            st.markdown("- Future goal cost = today's cost x (1 + goal inflation) ^ years.\n"
                        "- Monthly saving uses end-of-month payments and a monthly rate converted from the annual return.\n"
                        "- The return used is the average along the glide path, because money moves to safer assets over time.\n"
                        "- Existing savings, committee payouts and family money count towards the same goal.\n"
                        "- The simulation excludes taxes, fund-specific risks and changing market conditions.\n"
                        f"- Annual return assumptions: conventional growth 14%, income 11%, safe 9%; Shariah growth 14%, income 10%, safe 8.5%.")
        report = pd.DataFrame([
            ["Goal", cfg.name], ["Investment preference", cfg.style], ["Current goal cost", cfg.cost],
            ["Estimated future goal cost", round(future_goal, 2)], ["Years to goal", cfg.years],
            ["Monthly saving required (total)", round(needed_monthly, 2)], ["Your planned monthly contribution", cfg.monthly],
            ["Average return assumption", round(expected_return, 4)],
        ], columns=["Item", "Value"])
        st.download_button("Download my plan (CSV)", report.to_csv(index=False).encode("utf-8"),
                           file_name="sarmaya_guide_plan.csv", mime="text/csv")


# =====================================================================
# PAGE: LIVE GOAL PRICE
# =====================================================================

def page_price() -> None:
    hero("REPORT FEATURE 1", "Live Goal Price",
         "Calculators use a price typed once. Sarmaya Guide reprices the goal when the real price moves and shows the extra monthly amount.")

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
        warn(f"🔔 <b>Price alert:</b> {event}. Your plan now needs <b>{money(extra)} more every month</b> to stay on track.")
    elif extra < 0:
        info(f"🔔 <b>Price alert:</b> {event}. Good news: you need <b>{money(-extra)} less</b> each month.")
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
    hero("REPORT FEATURE 2", "Deadline Shield",
         "Money moves from growth to safety as the date comes closer. Fixed goals move earlier. Goals with several payments get a safe bucket for each payment.")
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
    hero("REPORT FEATURE 3", "Kameti Bridge",
         "Add your committees. A payout counts as money coming in, so your monthly saving falls and the app suggests how to invest the payout.")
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
    hero("REPORT FEATURE 4", "Income Rhythm",
         "For uneven earners: a small base amount every month, plus a share of each 'boost day' such as Eid bonus, harvest sale or remittance day.")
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
        st.write(f"🔔 On **{name}** ({mon}): save **{money(amt)}**")
    st.caption(f"Compared with saving {money(cfg.needed_monthly)} every month, the base amount is "
               f"{money(cfg.needed_monthly - base)} lower, which suits slow months.")


# =====================================================================
# PAGE: FAMILY GOAL POOL
# =====================================================================

def page_family() -> None:
    hero("REPORT FEATURE 5", "Family Goal Pool",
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
    m[3].metric("Pledges cover the plan", f"{pledge / need * 100:.0f}%" if need else "n/a")
    st.progress(float(min(paid / cfg.future_cost, 1.0)), text=f"{paid / cfg.future_cost * 100:.1f}% of the goal collected")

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

def page_confidence() -> None:
    hero("REPORT FEATURE 6", "Confidence Score and Rescue",
         "The plan is tested on 1,000 simulated market paths, including a 2008-style crash and a 2023-style inflation jump. "
         "If the score drops or a month is missed, three fixes with exact numbers appear.")
    N = cfg.months
    c1, c2, c3 = st.columns(3)
    scen_label = c1.radio("Market story", list(SCENARIOS), key="cf_scen")
    scen = SCENARIOS[scen_label]
    crash_pct = c1.slider("Crash hits at (% of the way)", 10, 95, 80, key="cf_crash") if scen == "crash" else 80
    aim_pct = c3.slider("Confidence you want (%)", 60, 95, 80, 5, key="cf_aim")
    aim = aim_pct / 100
    safer = safer_monthly(cfg, aim)
    mode = c2.radio("Monthly saving to test", ["My planned saving", "Basic plan (average case)", "Safer plan (for my target)", "Custom"], index=2, key="cf_mode")
    contrib = {"My planned saving": cfg.monthly, "Basic plan (average case)": cfg.needed_monthly, "Safer plan (for my target)": safer}.get(mode)
    if contrib is None:
        contrib = float(c2.number_input("Custom amount (PKR)", min_value=0, step=1000, value=int(cfg.monthly), key="cf_custom"))
    c2.caption(f"Testing {money(contrib)} a month. The basic plan only works if returns match the average, so it scores near 50%.")
    missed = c3.slider("Months missed at the start", 0, max(min(12, N - 1), 0), 0, key="cf_missed")

    sim = simulate(cfg, contrib, missed=missed, scenario=scen, crash_pct=crash_pct, extra=48)
    score = sim["score"] * 100
    p10, p50, p90 = fan_paths(sim, contrib, cfg.saved)

    g, f = st.columns([2, 3])
    with g:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=score, number={"suffix": "%"},
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=TEAL),
                       steps=[dict(range=[0, 50], color="#f6d5d9"), dict(range=[50, aim_pct], color="#fdf0c9"),
                              dict(range=[aim_pct, 100], color="#d4eee2")],
                       threshold=dict(line=dict(color="black", width=3), value=aim_pct))))
        fig.update_layout(title="Confidence Score")
        show(fig, 290)
        st.markdown(f"#### {score:.0f}% likely to reach {money(cfg.cost)} (in today's prices)")
        st.caption(f"Scenario: {scen_label}. The black line is your {aim_pct}% target.")
    with f:
        x = list(range(N + 1))
        cost_path = cfg.cost * (1 + np.median(sim["infl_i"])) ** (np.arange(N + 1) / 12)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=p90, line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=p10, fill="tonexty", fillcolor="rgba(23,107,89,.18)", line=dict(width=0), name="Middle 80% of outcomes"))
        fig.add_trace(go.Scatter(x=x, y=p50, name="Typical path", line=dict(color=TEAL, width=3)))
        fig.add_trace(go.Scatter(x=x, y=cost_path, name="Goal price", line=dict(color=GOLD, width=3, dash="dash")))
        fig.update_layout(title="1,000 simulated market paths", xaxis_title="Months from today", yaxis_title="PKR")
        show(fig, 340)

    st.subheader("🛟 Rescue plan")
    if sim["score"] >= aim and not st.checkbox("Show rescue options anyway", key="cf_show"):
        st.success(f"You are above your {aim_pct}% target. Try 'Months missed', a crash or an inflation jump to see Rescue work.")
    else:
        opt = rescue_options(cfg, sim, contrib, aim)
        r1, r2, r3 = st.columns(3)
        more = opt["save_more"] - contrib
        r1.markdown(card("1. Save more", f"Save <b>{money(opt['save_more'])}</b> a month ({money(max(more, 0))} more than now) to reach {aim_pct}%."), unsafe_allow_html=True)
        if opt["delay"] is None:
            r2.markdown(card("2. Move the date", "Even four more years is not enough at this saving level. Combine with option 1 or 3."), unsafe_allow_html=True)
        elif opt["delay"] == 0:
            r2.markdown(card("2. Move the date", "No delay needed."), unsafe_allow_html=True)
        else:
            nd = (today + pd.DateOffset(months=N + opt["delay"])).strftime("%b %Y")
            r2.markdown(card("2. Move the date", f"Move the goal by <b>{opt['delay']} months</b> to <b>{nd}</b> and keep saving {money(contrib)}."), unsafe_allow_html=True)
        new_t = cfg.cost * min(opt["lower_factor"], 1.0)
        r3.markdown(card("3. Lower the target", f"Aim for <b>{money(new_t)}</b> in today's prices (now {money(cfg.cost)}) and keep saving {money(contrib)}."), unsafe_allow_html=True)

    st.subheader("Stress-test dashboard")
    st.caption("Same saving, three market stories.")
    vals = []
    for label, key in SCENARIOS.items():
        s = simulate(cfg, contrib, missed=missed, scenario=key, crash_pct=crash_pct)
        vals.append((label, s["score"] * 100))
    fig = go.Figure(go.Bar(x=[v[0] for v in vals], y=[v[1] for v in vals], marker_color=[TEAL, RED, GOLD],
                           text=[f"{v[1]:.0f}%" for v in vals], textposition="outside"))
    fig.add_hline(y=aim_pct, line_dash="dash", line_color="black", annotation_text="your target")
    fig.update_layout(yaxis_range=[0, 110], yaxis_title="Chance of reaching the goal (%)")
    show(fig, 300)

    with st.expander("How the simulation works"):
        st.markdown(
            "- 1,000 random paths for growth, income and safe assets, with the glide path applied month by month.\n"
            "- Goal price inflation is also random around your assumption (standard deviation 3 points).\n"
            "- **2008-style crash:** growth assets fall 40% in one month. **2023-style inflation jump:** goal inflation +10 points, "
            "growth returns -6 points, income and safe returns +2 points.\n"
            "- Success means the savings are at least the goal price on the goal date.\n"
            "- Volatility assumptions: growth 22%, income 4%, safe 1% a year. These are illustrations, not forecasts.")


# =====================================================================
# PAGE: STRATEGY LAB
# =====================================================================

def page_lab() -> None:
    hero("ANALYSIS TOOL", "Strategy Lab",
         "Compare the glide path with other ways of investing, and find out which assumptions move your chance of success the most.")
    c1, c2 = st.columns(2)
    scen_label = c1.selectbox("Market story", list(SCENARIOS), key="lab_scen")
    scen = SCENARIOS[scen_label]
    contrib = float(c2.number_input("Monthly saving to test (PKR)", min_value=0, step=1000, value=int(cfg.monthly), key="lab_contrib"))

    st.subheader("1. Which strategy gives the best chance?")
    rows, ratios = [], {}
    for name in STRATEGIES:
        s = simulate(cfg, contrib, scenario=scen, strategy=name)
        ratio = s["final"] / s["cost"]
        ratios[name] = np.clip(ratio, 0, 3)
        rows.append({"Strategy": name, "Chance of reaching goal (%)": round(s["score"] * 100, 1),
                     "Typical outcome (% of goal)": round(float(np.median(ratio)) * 100, 0),
                     "Bad case, worst 10% (% of goal)": round(float(np.percentile(ratio, 10)) * 100, 0),
                     "Worst 1% (% of goal)": round(float(np.percentile(ratio, 1)) * 100, 0)})
    df = pd.DataFrame(rows)
    table(df)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["Strategy"], y=df["Chance of reaching goal (%)"], name="Chance of reaching goal", marker_color=TEAL))
    fig.add_trace(go.Bar(x=df["Strategy"], y=df["Bad case, worst 10% (% of goal)"], name="Bad case (worst 10%)", marker_color=C_GROWTH))
    fig.update_layout(barmode="group", title=f"Strategy comparison ({scen_label})", yaxis_title="%")
    show(fig, 340)
    fig = go.Figure()
    for name, arr in ratios.items():
        fig.add_trace(go.Box(y=arr * 100, name=name, boxpoints=False))
    fig.add_hline(y=100, line_dash="dash", line_color=GOLD, annotation_text="goal reached")
    fig.update_layout(title="Spread of outcomes (value at the goal date as % of goal price)", yaxis_title="% of goal", showlegend=False)
    show(fig, 340)
    best = df.sort_values("Chance of reaching goal (%)", ascending=False).iloc[0]
    glide = df[df["Strategy"] == STRATEGY_GLIDE].iloc[0]
    info(f"Highest chance of success here: <b>{best['Strategy']}</b> ({best['Chance of reaching goal (%)']:.0f}%). The glide path gives "
         f"<b>{glide['Chance of reaching goal (%)']:.0f}%</b> with a bad case of {glide['Bad case, worst 10% (% of goal)']:.0f}% of the goal. "
         "Holding more growth can raise the average but widens the bad case: the glide path trades some upside for date safety.")

    st.subheader("2. What moves your score the most?")
    base = simulate(cfg, contrib, scenario=scen)["score"] * 100
    N = cfg.months
    tests = [
        ("Returns 2 points lower", dict(ret_shift=-0.02)), ("Returns 2 points higher", dict(ret_shift=0.02)),
        ("Goal price rises 3 points faster", dict(infl_shift=0.03)), ("Goal price rises 3 points slower", dict(infl_shift=-0.03)),
        ("Goal costs 10% more", dict(cost_mult=1.10)), ("Goal costs 10% less", dict(cost_mult=0.90)),
    ]
    results = []
    for label, kw in tests:
        results.append((label, simulate(cfg, contrib, scenario=scen, **kw)["score"] * 100 - base))
    results.append(("Saving 20% less", simulate(cfg, contrib * 0.8, scenario=scen)["score"] * 100 - base))
    results.append(("Saving 20% more", simulate(cfg, contrib * 1.2, scenario=scen)["score"] * 100 - base))
    if N >= 9:
        results.append(("Goal date 6 months earlier", simulate(cfg, contrib, scenario=scen, months=N - 6)["score"] * 100 - base))
    results.append(("Goal date 6 months later", simulate(cfg, contrib, scenario=scen, months=N + 6)["score"] * 100 - base))
    results.sort(key=lambda x: abs(x[1]))
    fig = go.Figure(go.Bar(x=[r_[1] for r_ in results], y=[r_[0] for r_ in results], orientation="h",
                           marker_color=[TEAL if r_[1] >= 0 else RED for r_ in results],
                           text=[f"{r_[1]:+.0f} pts" for r_ in results], textposition="outside"))
    fig.update_layout(title=f"Change in chance of success (base case {base:.0f}%)", xaxis_title="Percentage points")
    show(fig, 420)

    st.subheader("3. Chance of success: monthly saving vs time")
    mults = [0.6, 0.8, 1.0, 1.2, 1.5]
    month_opts = sorted({max(6, N + d) for d in (-12, -6, 0, 6, 12)})
    z = [[simulate(cfg, contrib * m_, scenario=scen, months=mo)["score"] * 100 for mo in month_opts] for m_ in mults]
    fig = go.Figure(go.Heatmap(z=z, x=[f"{mo} months" for mo in month_opts], y=[money(contrib * m_) for m_ in mults],
                               colorscale=[[0, "#f6d5d9"], [0.5, "#fdf0c9"], [1, "#2a9d8f"]], zmin=0, zmax=100,
                               text=[[f"{v:.0f}%" for v in row] for row in z], texttemplate="%{text}"))
    fig.update_layout(title="Chance of reaching the goal (%)", xaxis_title="Time to the goal", yaxis_title="Monthly saving")
    show(fig, 340)
    st.caption("Reading the map: moving right gives more time to save, but the goal price also keeps rising.")


# =====================================================================
# PAGE: REAL MONEY & FEES
# =====================================================================

def page_money() -> None:
    hero("ANALYSIS TOOL", "Real Money & Fees",
         "Growth only matters after inflation and fees. Three tools show what your money really does.")
    tab1, tab2, tab3 = st.tabs(["Real Money Meter", "Fee drag", "Cost of waiting"])

    with tab1:
        infl_now = st.slider("Inflation today (%)", 0.0, 25.0, 9.7, 0.1, key="rm_infl")
        bank = st.slider("Bank savings rate you can earn (%)", 0.0, 20.0, 7.0, 0.5, key="rm_bank",
                         help="An editable assumption. Check your own bank's current rate.")
        rows = [("Cash at home", 0.0), ("Bank savings", bank), ("Sarmaya plan (avg)", cfg.path_return * 100), ("12-month T-bill (~12.5%)", 12.5)]
        real = [n - infl_now for _, n in rows]
        fig = go.Figure(go.Bar(x=[r_[0] for r_ in rows], y=real, marker_color=[TEAL if v >= 0 else RED for v in real],
                               text=[f"{v:+.1f}%" for v in real], textposition="outside"))
        fig.update_layout(title="Real gain after inflation (% a year)", yaxis_title="% a year")
        show(fig, 330)
        st.caption(f"Example: your money grows {cfg.path_return * 100:.1f}%, prices rise {infl_now:.1f}%, so the real gain is about "
                   f"{cfg.path_return * 100 - infl_now:+.1f}%. Cash at home loses {infl_now:.1f}% a year.")
        yrs = np.arange(0, int(max(cfg.years, 1) * 2) + 1)
        fig = go.Figure()
        for label, n in rows:
            fig.add_trace(go.Scatter(x=yrs, y=[100_000 * ((1 + n / 100) / (1 + infl_now / 100)) ** y for y in yrs], name=label, mode="lines"))
        fig.update_layout(title="What Rs100,000 can buy over time (today's prices)", xaxis_title="Years", yaxis_title="PKR (purchasing power)")
        show(fig, 340)

    with tab2:
        st.caption("Fees compound just like returns. See what different yearly fee levels do to the same saving plan.")
        yrs_p = st.slider("Years to project", 1, 30, max(int(round(cfg.years)), 3), key="fee_years")
        pay = st.number_input("Monthly saving (PKR)", 0, 100_000_000, int(cfg.monthly), 1_000, key="fee_pay")
        levels = {"No fee": 0.0, "Sarmaya Guide (0.50% + 0.30%)": 0.008, "Typical high-fee product (1.5%)": 0.015, "Very high fee (2.5%)": 0.025}
        fig = go.Figure()
        rows = []
        for label, fee in levels.items():
            proj = build_monthly_projection(cfg.saved, pay, yrs_p * 12, max(cfg.path_return - fee, -0.5))
            fig.add_trace(go.Scatter(x=proj["Month"] / 12, y=proj["Projected balance"], name=label))
            rows.append((label, float(proj["Projected balance"].iloc[-1])))
        fig.update_layout(title="Balance after fees", xaxis_title="Years", yaxis_title="PKR")
        show(fig, 360)
        no_fee = rows[0][1]
        table(pd.DataFrame([{"Fee level": r_[0], "Final balance": money(r_[1]), "Lost to fees": money(no_fee - r_[1])} for r_ in rows]))
        st.caption("Fee drag is a simple deduction from the annual return. The 0.50% advisory fee plus 0.30% fund-partner share are shown openly in the app.")

    with tab3:
        N = cfg.months
        delays = list(range(0, min(25, N - 1), 1))
        need = [monthly_payment_general(cfg.future_cost, N - d, cfg.path_return, cfg.saved) for d in delays]
        fig = go.Figure(go.Scatter(x=delays, y=need, mode="lines+markers", line=dict(color=RED, width=3)))
        fig.update_layout(title="Monthly saving needed if you start later (goal date stays the same)", xaxis_title="Months of delay", yaxis_title="PKR per month")
        show(fig, 340)
        if len(delays) > 6:
            st.metric("Waiting 6 months costs you", money(need[6] - need[0]) + " more every month")
        st.caption("The goal date and price do not wait. Starting earlier spreads the same goal over more payments and more compounding.")


# =====================================================================
# PAGE: ZAKAT & SHARIAH
# =====================================================================

def page_zakat() -> None:
    hero("ANALYSIS TOOL", "Zakat & Shariah",
         "Tools for Shariah-conscious users: a zakat estimator, income purification, and what the Islamic option changes in your plan.")
    tab1, tab2, tab3 = st.tabs(["Zakat estimator", "Purification", "Shariah vs conventional"])

    with tab1:
        st.caption("A calculator aid, not a religious ruling. Ask a qualified scholar about your situation.")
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
    hero("ANALYSIS TOOL", "My Progress", "Check whether you are on track, get catch-up advice, and collect badges.")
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

    badges = [("🌱 First step", saved > 0), ("💯 Rs100k club", saved >= 100_000), ("🔥 3-month streak", streak >= 3),
              ("🏔️ 6-month streak", streak >= 6), ("🎯 Halfway there", saved >= cfg.future_cost / 2), ("🏆 Goal hero", saved >= cfg.future_cost)]
    st.markdown("**Badges**")
    st.markdown("".join(f'<span class="chip {"on" if ok else "off"}">{n}</span>' for n, ok in badges), unsafe_allow_html=True)


# =====================================================================
# PAGE: BUSINESS MODEL
# =====================================================================

def page_business() -> None:
    hero("BUSINESS AND RISK", "Business Model",
         "Three revenue sources, no selling of personal data. Change the assumptions to see profit per user and break-even.")
    c1, c2, c3 = st.columns(3)
    avg_bal = c1.number_input("Average balance per user (PKR)", 10_000, 50_000_000, 500_000, 50_000, key="bm_bal")
    adv = c1.slider("Advisory fee (% a year)", 0.0, 2.0, 0.50, 0.05, key="bm_adv")
    dist = c1.slider("Distribution share from partners (% a year)", 0.0, 1.0, 0.30, 0.05, key="bm_dist")
    prem_price = c2.number_input("Premium plan (PKR per month)", 0, 5_000, 199, 10, key="bm_pp")
    prem_share = c2.slider("Users on Premium (%)", 0, 100, 15, key="bm_ps")
    cloud = c2.number_input("Cloud, SMS and e-KYC (PKR / user / year)", 0, 20_000, 600, 50, key="bm_cloud")
    support = c3.number_input("Support and compliance (PKR / user / year)", 0, 20_000, 900, 50, key="bm_sup")
    pay_fee = c3.number_input("Payment fees (PKR / user / year)", 0, 20_000, 150, 50, key="bm_pay")
    cac = c3.number_input("Customer acquisition cost (PKR per user)", 0, 50_000, 3_600, 100, key="bm_cac")
    life = c3.slider("Years a user stays", 1, 10, 3, key="bm_life")
    fixed = st.number_input("Fixed costs per year: team, licence, audit (PKR)", 0, 10**10, 36_000_000, 1_000_000, key="bm_fixed")

    rev_adv, rev_dist = avg_bal * adv / 100, avg_bal * dist / 100
    rev_prem = prem_price * 12 * prem_share / 100
    revenue = rev_adv + rev_dist + rev_prem
    cac_year = cac / life
    costs = cloud + support + pay_fee + cac_year
    profit = revenue - costs
    breakeven = fixed / profit if profit > 0 else float("inf")

    m = st.columns(4)
    m[0].metric("Revenue per user / year", money(revenue))
    m[1].metric("Cost per user / year", money(costs))
    m[2].metric("Profit per user / year", money(profit))
    m[3].metric("Break-even users", f"{breakeven:,.0f}" if np.isfinite(breakeven) else "no break-even")
    if np.isfinite(breakeven):
        st.caption(f"That is about {breakeven / 1_940_000 * 100:.1f}% of the 1.94 million individual mutual fund accounts in Pakistan (report, Section 7).")

    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Waterfall(
            x=["Advisory fee", "Distribution share", "Premium", "Cloud, SMS, e-KYC", "Support, compliance", "Payment fees", "Acquisition", "Profit"],
            measure=["relative"] * 7 + ["total"],
            y=[rev_adv, rev_dist, rev_prem, -cloud, -support, -pay_fee, -cac_year, 0],
            connector={"line": {"color": "#9aa8b1"}}))
        fig.update_layout(title="Per-user economics (PKR a year)")
        show(fig, 360)
    with b:
        users = np.linspace(0, max(60_000, (breakeven * 2 if np.isfinite(breakeven) else 60_000)), 40)
        fig = go.Figure(go.Scatter(x=users, y=users * profit - fixed, line=dict(color=TEAL, width=3)))
        fig.add_hline(y=0, line_dash="dash", line_color=GOLD)
        fig.update_layout(title="Yearly profit by number of active users", xaxis_title="Active users", yaxis_title="PKR")
        show(fig, 360)

    bals = np.arange(100_000, 2_000_001, 100_000)
    pr = [b_ * (adv + dist) / 100 + rev_prem - costs for b_ in bals]
    fig = go.Figure(go.Scatter(x=bals, y=pr, line=dict(color=C_INCOME, width=3)))
    fig.add_hline(y=0, line_dash="dash", line_color=RED)
    fig.update_layout(title="Profit per user vs average balance", xaxis_title="Average balance (PKR)", yaxis_title="PKR per user per year")
    show(fig, 300)
    st.caption("Fees must stay within SECP limits. The report's base case gives about Rs1,508 profit per user and break-even near 24,000 users.")


# =====================================================================
# PAGE: MARKET & COMPETITION
# =====================================================================

def page_market() -> None:
    hero("BUSINESS AND RISK", "Market & Competition", "How big the opportunity is, and where Sarmaya Guide sits against the alternatives.")
    c = st.columns(4)
    kpi(c[0], "MUTUAL FUND ASSETS", "Rs4.72 trn", "September 2026 (report)")
    kpi(c[1], "INDIVIDUAL FUND ACCOUNTS", "1.94 million", "Pakistan")
    kpi(c[2], "EQUITY SHARE OF FUND MONEY", "about 15%", "most savers hold little equity")
    kpi(c[3], "NATIONAL SAVINGS / GDP", "14.1%", "FY2026")

    st.subheader("Goal demand: Hajj alone")
    slots = 107_526
    low, high = slots * 1_200_000 / 1e9, slots * 1_300_000 / 1e9
    st.write(f"{slots:,} government-scheme Hajj slots for 2027 at Rs1.2 to 1.3 million each means roughly **Rs{low:,.0f} to {high:,.0f} billion** of goal spending in one year (report calculation).")
    fig = go.Figure(go.Bar(x=["At Rs1.2m per slot", "At Rs1.3m per slot"], y=[low, high], marker_color=[TEAL, GOLD],
                           text=[f"Rs{low:,.0f}bn", f"Rs{high:,.0f}bn"], textposition="outside"))
    fig.update_layout(title="Hajj 2027 goal spending (Rs billion)", yaxis_range=[0, high * 1.2])
    show(fig, 300)

    st.subheader("Comparison with existing options")
    feats = ["Regulated investing", "Goal-based portfolios", "Live goal price", "Date-based glide path",
             "Counts committee payouts", "Plans for uneven income", "Family goal pool", "Shariah-compliant option"]
    players = ["Sarmaya Guide", "Mahaana Wealth", "Emlaak (fund aggregator)", "Committees and gold"]
    data = {
        "Sarmaya Guide": ["Yes (planned)", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes", "Yes"],
        "Mahaana Wealth": ["Yes", "Yes", "Not publicly described", "Not publicly described", "No", "Not publicly described", "Not publicly described", "Yes"],
        "Emlaak (fund aggregator)": ["Yes, via partner funds", "Not publicly described", "No", "No", "No", "No", "No", "Funds vary"],
        "Committees and gold": ["No", "No", "No", "No", "Yes", "Partly", "Partly", "Not applicable"],
    }
    comp = pd.DataFrame(data, index=feats).reset_index().rename(columns={"index": "Feature"})
    table(comp)
    st.caption("Based on public descriptions reviewed in December 2026. Competitors may offer features that are not publicly described.")

    def score(txt: str) -> float:
        t = txt.lower()
        if t.startswith("yes"):
            return 1.0
        if t.startswith("partly") or t.startswith("funds vary"):
            return 0.5
        return 0.0

    z = [[score(data[p][i]) for p in players] for i in range(len(feats))]
    fig = go.Figure(go.Heatmap(z=z, x=players, y=feats, colorscale=[[0, "#f3f5f7"], [0.5, "#fdf0c9"], [1, "#2a9d8f"]], showscale=False,
                               text=[[data[p][i] for p in players] for i in range(len(feats))], texttemplate="%{text}"))
    fig.update_layout(title="Feature coverage (publicly described)", yaxis_autorange="reversed")
    show(fig, 400)
    totals = [sum(score(data[p][i]) for i in range(len(feats))) for p in players]
    fig = go.Figure(go.Bar(x=players, y=totals, marker_color=[TEAL, SLATE, SLATE, SLATE], text=[f"{t:.1f} / 8" for t in totals], textposition="outside"))
    fig.update_layout(title="Feature coverage score", yaxis_range=[0, 9.5])
    show(fig, 300)
    info("<b>What is original:</b> global robo-advisors already use glide paths and probability scores. The new part is the combination, and the fit to "
         "Pakistan: committees, Hajj instalments, uneven income and family pooling.")


# =====================================================================
# PAGE: RISKS & COMPLIANCE
# =====================================================================

def page_risks() -> None:
    hero("BUSINESS AND RISK", "Risks & Compliance", "What could go wrong, how it is reduced, and which rules apply in Pakistan.")
    risks = pd.DataFrame([
        ["Credit", "A fund company or the government pays late or fails", 2, 4, "Government securities in the Safe Path; diversified funds from rated managers; platform never lends; never says 'guaranteed'"],
        ["Fraud", "Fake account, stolen identity, money moved out", 3, 4, "NADRA check with selfie match, device binding, withdrawals only to the user's verified bank account"],
        ["Cyber", "Hackers reach CNIC records or logins", 3, 5, "Encryption, multi-factor login, penetration tests, audit logs, minimum data kept"],
        ["Liquidity", "Cash not available on the payment date or in an emergency", 2, 4, "Daily-dealing funds, payment money moved to cash-like assets before due date, 10% Shock Buffer"],
        ["Adoption and trust", "Families do not trust an app or quit after a bad month", 4, 3, "Urdu interface and voice, Rs1,000 start, licence shown in app, employer partnerships, Shariah adviser"],
        ["Interest rate and inflation", "Rates fall on reinvestment or inflation exceeds the plan", 4, 3, "Rate Lock, Live Goal Price and Real Money Meter"],
        ["Market", "The growth part of the portfolio falls in value", 4, 4, "Glide path, Deadline Shield and risk-based growth cap"],
        ["Model", "Simulation assumptions turn out wrong", 3, 4, "Cautious assumptions, ranges not single numbers, yearly review, independent model check"],
    ], columns=["Risk", "What could go wrong", "Likelihood (1-5)", "Impact (1-5)", "How it is reduced"])
    st.caption("Likelihood and impact scores are the team's illustrative judgement for this prototype, not measured data.")
    risks["Score"] = risks["Likelihood (1-5)"] * risks["Impact (1-5)"]
    fig = go.Figure(go.Scatter(x=risks["Likelihood (1-5)"], y=risks["Impact (1-5)"], mode="markers+text", text=risks["Risk"], textposition="top center",
                               marker=dict(size=risks["Score"] * 2.6 + 10, color=risks["Score"], colorscale=[[0, "#2a9d8f"], [0.5, "#f2b134"], [1, "#c44d56"]], opacity=0.8)))
    fig.update_layout(title="Risk map (bigger and redder = more serious)", xaxis_title="Likelihood", yaxis_title="Impact",
                      xaxis_range=[0.5, 5.5], yaxis_range=[1.5, 5.8])
    show(fig, 420)
    table(risks.sort_values("Score", ascending=False).drop(columns=["Score"]))

    st.subheader("Regulators and rules in Pakistan")
    r = st.columns(2)
    r[0].markdown(card("Securities and Exchange Commission of Pakistan (SECP)", "Licenses investment advisers (NBFC route) and funds. Draft rules on 'digital investment advisers' and robo advice exist; the final wording must be checked. Disclosure, suitability and IT-security rules are assumed."), unsafe_allow_html=True)
    r[1].markdown(card("State Bank of Pakistan (SBP)", "Oversees payment channels such as Raast, used through partner banks and wallets."), unsafe_allow_html=True)
    r = st.columns(2)
    r[0].markdown(card("Anti-money laundering", "The Anti-Money Laundering Act, 2010 and SECP AML/CFT regulations require identity checks before an account is opened."), unsafe_allow_html=True)
    r[1].markdown(card("Cybercrime and data", "The Prevention of Electronic Crimes Act, 2016 covers hacking and data theft; data-protection duties cover how personal data is kept."), unsafe_allow_html=True)

    st.subheader("Compliance roadmap")
    phases = pd.DataFrame({
        "Phase": ["Phase 1", "Phase 2", "Phase 3"],
        "What happens": ["Operate under a licensed partner; full fee disclosure; no guaranteed returns; independent Shariah adviser",
                         "Apply for the platform's own Investment Adviser licence; add Kameti Record after legal advice",
                         "Wider partner network, employer programmes and deeper data feeds"],
    })
    table(phases)


# =====================================================================
# PAGE: STRATEGY & METHODOLOGY
# =====================================================================

def page_method() -> None:
    hero("LEARN", "Strategy & Methodology", "How a recommendation is made, how the platform works, and the maths behind every number.")
    tabs = st.tabs(["Recommendation logic", "User journey", "Formulas", "Technology", "Report example"])

    with tabs[0]:
        st.markdown("The platform is goal-first. It looks at the deadline, the ability to save, comfort with ups and downs and the chosen investment universe.")
        steps = [("01", "Understand the goal", "Purpose, today's cost and the date the money is needed."),
                 ("02", "Estimate the future cost", "Apply a goal-specific inflation assumption."),
                 ("03", "Check suitability", "Income, expenses, debts and comfort with risk."),
                 ("04", "Select the investment universe", "Conventional, Shariah-compliant or a clearly shown blend."),
                 ("05", "Build a date-based portfolio", "Growth, income and capital-preservation, with growth reduced as the deadline nears."),
                 ("06", "Monitor and adjust", "Recalculate when prices, contributions, committee payouts or circumstances change.")]
        for n, t_, d in steps:
            with st.container(border=True):
                a, b = st.columns([0.1, 0.9])
                a.markdown(f"### {n}")
                b.markdown(f"**{t_}**")
                b.write(d)
        st.markdown("**The three approaches**")
        st.markdown("- **Conventional:** conventional mutual funds and eligible instruments from regulated providers.\n"
                    "- **Shariah-compliant:** Shariah-screened equity, Islamic income funds and Sukuk; product-level certification matters.\n"
                    "- **Blended:** both universes, with the split shown openly. A blend does not make a non-compliant product compliant.")
        info("A person saving for a fixed Hajj payment next year has a different need from someone saving for a flexible house deposit in ten years. The same portfolio should not be recommended to both.")

    with tabs[1]:
        journey = [("1. Sign up and verify", "Mobile number, CNIC and selfie. NADRA verification, SECP and AML/CFT checks."),
                   ("2. Create profile", "Six risk questions; choose Shariah-compliant or conventional."),
                   ("3. Set financial goal", "Goal, date, cost; fixed or flexible; add committee or family money."),
                   ("4. Review plan", "Projected cost, monthly saving and Confidence Score."),
                   ("5. Add funds", "Monthly payments by bank or wallet through Raast."),
                   ("6. Invest funds", "A licensed asset manager invests; CDC or a custodian keeps records."),
                   ("7. Monitor progress", "Statements, alerts and plan updates within authorised limits."),
                   ("8. Withdraw funds", "Money goes to the user's verified bank account or Hajj payment channel.")]
        for i in range(0, 8, 4):
            cols = st.columns(4)
            for col, (t_, d) in zip(cols, journey[i:i + 4]):
                col.markdown(card(t_, d), unsafe_allow_html=True)
            st.write("")
        info("<b>The platform never holds client money.</b> From step 5, money moves between the user's bank, partner funds and the custodian.")
        st.markdown("**Who does what**")
        st.markdown("- **Users** set goals and add money.\n- **The platform** makes the plan, runs the rules and shows progress.\n"
                    "- **Partners** are asset managers, the custodian, banks and wallets, and NADRA.\n- **Regulators** are SECP (advisers and funds) and SBP (payments and banks).")

    with tabs[2]:
        st.markdown("**Future cost of the goal**")
        st.latex(r"C_T = C_0\,(1+g)^{T}")
        st.markdown("**Monthly saving needed** (monthly rate $r=(1+R)^{1/12}-1$, $n$ months, savings $S$, one-off inflows $L_m$)")
        st.latex(r"PMT=\dfrac{C_T-S(1+r)^{n}-\sum_m L_m(1+r)^{\,n-m}}{\dfrac{(1+r)^{n}-1}{r}}")
        st.markdown("**Glide path:** the growth share $w_g(t)$ falls as the time left falls, and is capped by the user's risk level.")
        st.latex(r"w_g(t)=\min\!\big(w^{\text{glide}}_g(T-t),\ \text{cap}_{\text{risk}}\big)")
        st.markdown("**Confidence Score** over $N=1000$ simulated paths, where $W_i$ is the final savings and $C_i$ the goal price on path $i$")
        st.latex(r"\text{Score}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\{W_i\ge C_i\}")
        st.markdown("**Final savings on a path**")
        st.latex(r"W_{t+1}=W_t\,(1+R_t)+c,\qquad R_t=\sum_{a}w_{a,t}\,r_{a,t}")
        st.markdown("**Real gain** (approximation used in the Real Money Meter)")
        st.latex(r"\text{real gain}\approx \text{nominal return}-\text{inflation}")
        st.markdown("**Rescue: save more.** On each path the saving that just reaches the goal is $c_i=(C_i-W^{0}_i)/A_i$, where $A_i$ is the growth factor of one rupee saved each month. "
                    "The rescue amount is the quantile of $c_i$ at the confidence level the user wants.")

    with tabs[3]:
        tech = pd.DataFrame([
            ["Mobile app (Android-first, Urdu and English)", "Registration, goals, dashboard, alerts", "Accessible, even for users with limited digital literacy"],
            ["Payment APIs (Raast, banks, wallets)", "Monthly contributions and goal withdrawals", "Low-cost, convenient digital payments"],
            ["Digital identity (NADRA e-KYC)", "CNIC and selfie checks", "Secure remote onboarding and KYC/AML compliance"],
            ["Real-time data APIs", "Hajj costs, inflation, gold prices, fund NAVs, T-bill yields", "Keeps goal prices and monthly amounts current"],
            ["Robo-advisory engine (Python)", "Risk profile, timelines, glide path", "Consistent, explainable rules"],
            ["Monte Carlo simulation", "Inflation and return scenarios, goal probability", "Shows uncertainty instead of guaranteed returns"],
            ["AI, machine learning and analytics", "Missed-payment prediction, reminders, insights", "Improves saving consistency"],
            ["Cloud and cybersecurity", "Encrypted storage, multi-factor login, audit logs", "Data security and scalability"],
        ], columns=["Technology", "Used for", "Why it is needed"])
        table(tech)
        st.caption("This prototype implements the Python robo-advisory engine and the Monte Carlo simulation. The other items are described in the report and would be integrated in a real product.")

    with tabs[4]:
        st.markdown("Hira's wedding from the report (Table 3), recomputed here with the report's convention: monthly rate = annual rate / 12.")
        price0, g, yrs, n, R = 1_500_000, 0.12, 3, 36, 0.11
        fut = price0 * (1 + g) ** yrs
        rm = R / 12
        fac = ((1 + rm) ** n - 1) / rm
        pmt = fut / fac
        pmt_k = (fut - 300_000 * (1 + rm) ** (n - 12)) / fac
        tbl = pd.DataFrame({"Step": ["Price today", "Price after 3 years at 12% a year", "Monthly saving (36 months, 11% a year)",
                                     "Monthly saving with Rs300,000 committee payout in month 12", "Saved each month by Kameti Bridge"],
                            "Result": [money(price0), money(fut), money(pmt), money(pmt_k), money(pmt - pmt_k)]})
        table(tbl)
        st.caption("The main planner uses an effective monthly rate, (1+R)^(1/12)-1, so its numbers differ slightly from this table.")


# =====================================================================
# PAGE: GLOSSARY
# =====================================================================

def page_glossary() -> None:
    hero("LEARN", "Glossary", "Plain-language meanings of the terms used in the app.")
    terms = {
        "Robo-advisor": "A service that gives investment advice and manages money using fixed rules, with no human advisor for each client.",
        "Glide path": "A plan that moves money from growth assets to safer assets as the goal date gets closer.",
        "Goal-based investing": "Investing for a specific purpose and date (a wedding, Hajj) instead of for 'returns' in general.",
        "Inflation": "The rate at which prices rise. Your money loses buying power if it grows slower than prices.",
        "Real return": "Return after taking away inflation. Growth of 11% with 9.7% inflation is about 1.3% real.",
        "Nominal return": "Return before inflation.",
        "Monte Carlo simulation": "Running a plan through many random market paths to see how often it succeeds.",
        "Confidence Score": "The share of simulated paths in which the savings reach the goal price on the goal date.",
        "Volatility": "How much returns jump up and down. Higher volatility means a wider range of outcomes.",
        "Kameti (committee)": "A rotating savings group where members pay a fixed amount and each takes the pool in turn.",
        "T-bill": "A short-term government security. Safe compared with companies, but not 'guaranteed' in every sense.",
        "Sukuk": "Islamic bonds backed by assets or business activity rather than interest.",
        "Shariah-compliant": "Follows Islamic finance rules, certified by a qualified Shariah board.",
        "Zakat": "Yearly 2.5% obligation on eligible wealth above the nisab threshold.",
        "Nisab": "The minimum wealth after which zakat becomes due.",
        "Purification": "Giving away any small non-compliant part of investment income.",
        "NAV": "Net asset value: the price of one unit of a mutual fund.",
        "Asset management company (AMC)": "A licensed company that manages mutual funds.",
        "Custodian (CDC)": "An institution that keeps investors' units and securities safe and records ownership.",
        "SECP": "Securities and Exchange Commission of Pakistan: licenses advisers and funds.",
        "SBP": "State Bank of Pakistan: oversees banks and payment systems such as Raast.",
        "Raast": "Pakistan's instant payment system.",
        "KYC / AML": "Know-your-customer and anti-money-laundering checks done before opening an account.",
        "e-KYC": "Identity verification done digitally, for example with a CNIC and selfie.",
        "Shock Buffer": "A 10% part of the savings kept in cash-like assets for emergencies.",
        "Safe Path": "The part of the plan held in lower-risk government and cash-like assets. Lower risk, never 'guaranteed'.",
        "Break-even": "The number of users at which yearly revenue covers yearly costs.",
        "Rescue": "Three ready fixes when the plan slips: save more, move the date or lower the target.",
    }
    q = st.text_input("Search a term", key="gl_q").strip().lower()
    rows = [{"Term": k, "Meaning": v} for k, v in terms.items() if q in k.lower() or q in v.lower()]
    if rows:
        table(pd.DataFrame(rows))
    else:
        st.info("No matching term.")


# =====================================================================
# PAGE: ABOUT & LIMITATIONS
# =====================================================================

def page_about() -> None:
    hero("LEARN", "About Sarmaya Guide", "A proposed Pakistan-focused robo-advisory and wealth-technology platform.")
    st.write("Sarmaya Guide helps households plan for goals with a known or estimated deadline, while making investment choices easier to understand.")
    st.markdown("### What this prototype demonstrates")
    st.markdown("- Goal-based future-cost estimation and monthly saving.\n- Conventional, Shariah-compliant and blended investment preferences.\n"
                "- Risk-aware, date-based glide path allocation.\n- The six report features: Live Goal Price, Deadline Shield, Kameti Bridge, Income Rhythm, Family Goal Pool, Confidence Score and Rescue.\n"
                "- Strategy comparison, sensitivity analysis and stress tests on 1,000 simulated market paths.\n- Real return, fee drag, cost of waiting and a zakat estimator.\n"
                "- Business model, market comparison and risk analysis.")
    st.markdown("### What it does not do")
    st.warning("This is an academic prototype, not a live investment service. It does not connect to a broker, asset management company, bank, Raast, NADRA or CDC. "
               "It does not verify identity, place orders, hold money, retrieve live NAVs or T-bill rates, or guarantee investment outcomes.")
    st.markdown("### Important implementation considerations")
    st.markdown("1. **Regulatory model:** a production service needs the right SECP permissions or a licensed partner, with legal review.\n"
                "2. **Shariah governance:** Islamic products need approval by qualified Shariah scholars and published documentation.\n"
                "3. **Data quality:** goal prices, inflation, NAVs and yields must come from verified sources with update dates.\n"
                "4. **Suitability:** a real risk assessment separates willingness to take risk from ability to bear losses.\n"
                "5. **Security and privacy:** secure identity checks, consent, encryption, access controls, audit logs and a data-retention policy.\n"
                "6. **No guaranteed returns:** all projections are scenarios with risk disclosures, not promises.")
    st.markdown("### Model limitations")
    st.markdown("- Return and volatility numbers are illustrations, not forecasts. Real markets can behave differently.\n"
                "- Asset returns are simulated independently; real asset classes can move together in a crisis.\n"
                "- Taxes, fund-specific risk and trading costs are not modelled.\n"
                "- Goal inflation is random around one average; a real price feed would replace it.")
    st.markdown("### Suggested future integrations")
    st.markdown("- Licensed asset management companies for fund data and transactions.\n- Partner banks and authorised payment providers.\n"
                "- Verified data providers for goal prices and markets.\n- Identity-verification services.\n- A qualified Shariah adviser.")


# =====================================================================
# ROUTER
# =====================================================================

PAGES = {
    "Overview": page_overview, "Plan your goal": page_plan, "Live Goal Price": page_price, "Deadline Shield": page_shield,
    "Kameti Bridge": page_kameti, "Income Rhythm": page_rhythm, "Family Goal Pool": page_family,
    "Confidence & Rescue": page_confidence, "Strategy Lab": page_lab, "Real Money & Fees": page_money,
    "Zakat & Shariah": page_zakat, "My Progress": page_progress, "Business Model": page_business,
    "Market & Competition": page_market, "Risks & Compliance": page_risks, "Strategy & Methodology": page_method,
    "Glossary": page_glossary, "About & Limitations": page_about,
}
PAGES[page]()

st.divider()
st.markdown(
    '<p class="small-muted">Sarmaya Guide is an academic demonstration. Investment values can rise or fall. Illustrative assumptions and '
    'past performance do not guarantee future results. Consider fees, taxes, liquidity, inflation and the possibility of loss before '
    'making an investment decision.</p>',
    unsafe_allow_html=True,
)
