import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Developer Inspection Dashboard",
    page_icon="📊",
    layout="wide",
)

DATA_FILE = Path(__file__).parent / "final_checklist_v6.csv"

PRIORITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

PRIORITY_COLORS = {
    "CRITICAL": "#E5484D",
    "HIGH": "#F5902E",
    "MEDIUM": "#E9B824",
    "LOW": "#2FA37A",
}

SENTIMENT_COLORS = {
    "negative": "#E5484D",
    "neutral": "#A3A9B8",
    "positive": "#2FA37A",
}

ACCENT = "#0F766E"

REQUIRED_COLUMNS = [
    "app_name",
    "review",
    "rating",
    "predicted_sentiment",
    "predicted_inconsistency",
    "display_issue_category",
    "inspection_priority",
    "priority_score",
    "inspection_reason",
    "sentiment_confidence",
    "issue_confidence",
    "is_reliable",
]

# Categories where the issue classifier had very few training samples
# (0% F1 in the evaluation). Suggestions for these need manual checking.
WEAK_CATEGORIES = {"ui_design", "login_verification", "service_availability"}

SUGGESTIONS = {
    "performance": (
        "Investigate slow loading, app crashes and performance bottlenecks. "
        "Review startup time, memory usage and performance on low-end devices."
    ),
    "service_quality": (
        "Investigate recurring service failures and reliability problems. "
        "Review service logs and test affected user workflows."
    ),
    "customer_service": (
        "Review customer support response times and complaint-resolution "
        "processes. Identify recurring unanswered customer concerns."
    ),
    "account_issue": (
        "Investigate account management problems, including account access, "
        "recovery and account-related errors."
    ),
    "feature_request": (
        "Review frequently requested features and evaluate their feasibility "
        "and potential value to users."
    ),
    "service_availability": (
        "Investigate service downtime and availability problems. "
        "Review uptime monitoring and infrastructure reliability."
    ),
    "login_verification": (
        "Review the login and verification process. Investigate failed "
        "authentication attempts and difficulties receiving verification codes."
    ),
    "ui_design": (
        "Review interface usability, navigation and visual consistency. "
        "Identify areas where users have difficulty completing tasks."
    ),
    "other": (
        "Inspect the example reviews to identify the underlying problem "
        "before deciding on a corrective action."
    ),
}

CATEGORY_NAMES = {
    "performance": "Performance",
    "service_quality": "Service Quality",
    "customer_service": "Customer Service",
    "account_issue": "Account Issues",
    "feature_request": "Feature Requests",
    "service_availability": "Service Availability",
    "login_verification": "Login & Verification",
    "ui_design": "UI Design",
    "no_issue": "No Issue",
    "other": "Other",
}


# ==================================================
# STYLING
# ==================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, button, input, textarea {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, var(--bg) 0%, var(--bg2) 100%);
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Hide default Streamlit chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------- Hero ---------- */
.hero {
    background: linear-gradient(120deg, #0B5F59 0%, #0F8A7E 55%, #19B5A3 100%);
    border-radius: 20px;
    padding: 2rem 2.4rem;
    margin-bottom: 1.4rem;
    color: #fff;
    box-shadow: 0 12px 30px rgba(15, 118, 110, 0.28);
    position: relative;
    overflow: hidden;
}
.hero::before, .hero::after {
    content: "";
    position: absolute;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.09);
}
.hero::before { width: 260px; height: 260px; right: -60px; top: -90px; }
.hero::after  { width: 170px; height: 170px; right: 150px; bottom: -100px; }
.hero h1 {
    margin: 0 0 .45rem 0;
    padding: 0;
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #fff;
}
.hero p.lead {
    margin: 0 0 .7rem 0;
    font-size: 1.04rem;
    color: rgba(255, 255, 255, 0.92);
    max-width: 760px;
}
.hero span.tag {
    display: inline-block;
    padding: .28rem .85rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.18);
    font-size: .8rem;
    font-weight: 500;
    backdrop-filter: blur(4px);
}

/* ---------- Section headings ---------- */
div[data-testid="stHeading"] h3 {
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--text);
    border-left: 5px solid var(--accent);
    padding-left: .7rem;
    margin-top: .2rem;
}

/* ---------- KPI cards ---------- */
.kpi {
    background: var(--card);
    border-radius: 16px;
    padding: 1rem 1.1rem 1.05rem 1.1rem;
    border: 1px solid var(--border);
    border-top: 4px solid var(--accent);
    box-shadow: 0 4px 14px rgba(31, 37, 68, 0.06);
    transition: transform .18s ease, box-shadow .18s ease;
    height: 100%;
}
.kpi:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 22px rgba(31, 37, 68, 0.12);
}
.kpi-label {
    font-size: .76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .05em;
    color: var(--muted);
    min-height: 2.3em;
    line-height: 1.25;
}
.kpi-value {
    font-size: 1.95rem;
    font-weight: 800;
    color: var(--accent);
    line-height: 1.2;
    margin-top: .25rem;
}

/* ---------- Bordered containers (chart cards) ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card);
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 14px rgba(31, 37, 68, 0.05);
}

/* ---------- Tabs ---------- */
div[data-baseweb="tab-list"] {
    gap: .4rem !important;
    background: transparent !important;
    padding: 0 !important;
    border: none !important;
    box-shadow: none !important;
}
button[data-baseweb="tab"] {
    height: 48px !important;
    padding: 0 1.3rem !important;
    border-radius: 10px 10px 0 0 !important;
    background: transparent !important;
    color: var(--muted) !important;
}
button[data-baseweb="tab"] p {
    font-size: 1rem !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"]:hover {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
    box-shadow: none !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: var(--accent) !important;
    height: 3px !important;
    border-radius: 3px;
}
div[data-baseweb="tab-border"] { background-color: var(--border) !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--side1) 0%, var(--side2) 100%);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] h2 {
    font-weight: 800;
    color: var(--side-title);
}

/* ---------- Expanders ---------- */
div[data-testid="stExpander"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    box-shadow: 0 3px 10px rgba(31, 37, 68, 0.05);
    overflow: hidden;
    margin-bottom: .6rem;
}
div[data-testid="stExpander"] summary {
    font-weight: 600;
    color: var(--text);
}

/* ---------- Tables ---------- */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 14px rgba(31, 37, 68, 0.05);
}

/* ---------- Alerts ---------- */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid var(--border);
    padding: .5rem 1.1rem;
    transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--accent);
    color: var(--accent);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.18);
}

/* ---------- Captions & dividers ---------- */
div[data-testid="stCaptionContainer"] { color: var(--muted); }
hr { border-color: var(--border) !important; margin: 1.6rem 0 !important; }
</style>
"""


PALETTES = {
    "light": {
        "bg": "#F4F7F7", "bg2": "#EBF1F1", "card": "#FFFFFF", "border": "#E1E8E8",
        "text": "#1B2B2A", "muted": "#64757A", "side1": "#FFFFFF", "side2": "#EEF5F4",
        "side-title": "#0F766E", "grid": "#EAF0F0", "chart-font": "#3A4D4D",
        "accent": "#0F766E", "accent-soft": "#E1F3F0",
    },
    "dark": {
        "bg": "#0D1517", "bg2": "#111C1F", "card": "#162427", "border": "#243A3E",
        "text": "#E6F2F1", "muted": "#8FA8AA", "side1": "#111C1F", "side2": "#0D1517",
        "side-title": "#5EEAD4", "grid": "#213539", "chart-font": "#BFD6D5",
        "accent": "#2DD4BF", "accent-soft": "#16393B",
    },
}


def current_mode():
    """'dark' or 'light', following the theme chosen in Streamlit's Settings menu."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def palette():
    return PALETTES[current_mode()]


def inject_css():
    variables = "".join(f"--{k}:{v};" for k, v in palette().items())
    st.markdown(f"<style>:root{{{variables}}}</style>", unsafe_allow_html=True)
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def kpi_card(label, value, accent):
    return (
        f'<div class="kpi" style="--accent:{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"</div>"
    )


def style_fig(fig):
    """Shared look for every Plotly chart."""
    pal = palette()
    fig.update_layout(
        font=dict(family="Inter, sans-serif", size=13, color=pal["chart-font"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor=pal["card"], font_size=13, font_color=pal["text"],
            bordercolor=pal["border"],
        ),
    )
    fig.update_xaxes(gridcolor=pal["grid"], zeroline=False, linecolor=pal["border"])
    fig.update_yaxes(gridcolor=pal["grid"], zeroline=False, linecolor=pal["border"])
    return fig


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def readable_category(category):
    category = str(category)

    if category.lower().startswith("other ("):
        detail = category[7:-1]
        return f"Other ({detail.title()})"

    return CATEGORY_NAMES.get(
        category.lower(),
        category.replace("_", " ").title(),
    )


def category_key(category):
    """'other (delivery)' -> 'other', 'ui_design' -> 'ui_design'."""
    return str(category).lower().split(" (")[0]


def normalize_flag(value):
    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return value != 0

    return str(value).strip().lower() in ["yes", "true", "1", "1.0"]


EMAIL_PATTERN = r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
PHONE_PATTERN = r"(?<!\w)(?:\+?\d[\d\s-]{7,}\d)(?!\w)"


def redact_series(series):
    """Mask emails and phone-like numbers in review text."""
    return (
        series.fillna("")
        .astype(str)
        .str.replace(EMAIL_PATTERN, "[EMAIL]", regex=True)
        .str.replace(PHONE_PATTERN, "[PHONE/NUMBER]", regex=True)
    )


def prepare_data(df):
    """Validate columns and clean types. Works for the base file and uploads."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()

    df["priority_score"] = pd.to_numeric(df["priority_score"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    df["predicted_inconsistency"] = df["predicted_inconsistency"].apply(normalize_flag)
    df["is_reliable"] = df["is_reliable"].apply(normalize_flag)

    df["inspection_priority"] = (
        df["inspection_priority"].astype(str).str.upper().str.strip()
    )

    df["predicted_sentiment"] = (
        df["predicted_sentiment"].fillna("Unknown").astype(str).str.lower().str.strip()
    )

    df["display_issue_category"] = (
        df["display_issue_category"].fillna("Unknown").astype(str)
    )

    df["app_name"] = df["app_name"].astype(str).str.strip()

    # Privacy: mask contact details everywhere (tables, search, downloads)
    df["review"] = redact_series(df["review"])

    return df


@st.cache_data
def load_base_data(file_modified_time):
    """The modified time is part of the cache key, so replacing the CSV
    file refreshes the dashboard automatically."""
    return pd.read_csv(DATA_FILE)


def get_data():
    base = load_base_data(DATA_FILE.stat().st_mtime)
    extra = st.session_state.get("uploaded_data")

    if extra is not None:
        base = pd.concat([base, extra], ignore_index=True)
        base = base.drop_duplicates(subset=["app_name", "review"], keep="last")

    return prepare_data(base)


def top_issue_name(df):
    issues = df[df["display_issue_category"].str.lower() != "no_issue"]
    if issues.empty:
        return "None"
    return readable_category(issues["display_issue_category"].value_counts().idxmax())


# ==================================================
# SINGLE APP VIEW
# ==================================================

def render_app_view(app_data, selected_app):
    total_reviews = len(app_data)

    st.caption(
        f"Analysis based on {total_reviews:,} available reviews for {selected_app}."
    )

    # ---------------- Overview cards ----------------
    st.subheader("Application Overview")

    priority_counts = (
        app_data["inspection_priority"]
        .value_counts()
        .reindex(PRIORITY_ORDER, fill_value=0)
    )

    mismatch_count = int(app_data["predicted_inconsistency"].sum())
    mismatch_rate = mismatch_count / total_reviews * 100 if total_reviews else 0

    low_conf_count = int((~app_data["is_reliable"]).sum())
    low_conf_rate = low_conf_count / total_reviews * 100 if total_reviews else 0

    cards = [
        ("Total Reviews", f"{total_reviews:,}", ACCENT),
        ("Critical", int(priority_counts["CRITICAL"]), PRIORITY_COLORS["CRITICAL"]),
        ("High", int(priority_counts["HIGH"]), PRIORITY_COLORS["HIGH"]),
        ("Medium", int(priority_counts["MEDIUM"]), PRIORITY_COLORS["MEDIUM"]),
        ("Low", int(priority_counts["LOW"]), PRIORITY_COLORS["LOW"]),
        ("Possible Rating–Text Mismatch", f"{mismatch_rate:.1f}%", "#3B82F6"),
        ("Low-Confidence Predictions", f"{low_conf_rate:.1f}%", "#64748B"),
    ]

    for col, (label, value, accent) in zip(st.columns(len(cards)), cards):
        col.markdown(kpi_card(label, value, accent), unsafe_allow_html=True)

    st.write("")
    st.caption(
        "Rating–text mismatch is a rule-based flag and may include false alarms, "
        "so treat it as a hint for manual checking. Low-confidence predictions "
        "are reviews where the models were less certain."
    )

    # ---------------- Needs attention now ----------------
    st.divider()
    st.subheader("🚨 Needs Attention Now")

    urgent = app_data[app_data["inspection_priority"] == "CRITICAL"]
    urgent_label = "critical"

    if urgent.empty:
        urgent = app_data[app_data["inspection_priority"] == "HIGH"]
        urgent_label = "high-priority"

    urgent = urgent.sort_values("priority_score", ascending=False).head(10)

    if urgent.empty:
        st.success("No critical or high-priority reviews for this application.")
    else:
        st.caption(f"Top {len(urgent)} {urgent_label} reviews by priority score.")
        urgent_view = urgent[
            ["review", "rating", "display_issue_category", "inspection_reason"]
        ].copy()
        urgent_view["display_issue_category"] = urgent_view[
            "display_issue_category"
        ].apply(readable_category)
        urgent_view = urgent_view.rename(
            columns={
                "review": "User Review",
                "rating": "Rating",
                "display_issue_category": "Issue",
                "inspection_reason": "Why it is flagged",
            }
        )
        st.dataframe(
            urgent_view,
            width="stretch",
            hide_index=True,
            column_config={
                "User Review": st.column_config.TextColumn(width="large"),
                "Why it is flagged": st.column_config.TextColumn(width="large"),
            },
        )

    # ---------------- Charts ----------------
    st.divider()
    st.subheader("Review Analysis")

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.markdown("**Inspection Priority Distribution**")

            priority_chart = pd.DataFrame(
                {
                    "Priority": PRIORITY_ORDER,
                    "Reviews": [int(priority_counts[p]) for p in PRIORITY_ORDER],
                }
            )

            fig_priority = px.bar(
                priority_chart,
                x="Priority",
                y="Reviews",
                color="Priority",
                color_discrete_map=PRIORITY_COLORS,
                category_orders={"Priority": PRIORITY_ORDER},
                text="Reviews",
            )
            fig_priority.update_traces(
                textposition="outside",
                marker_line_width=0,
                cliponaxis=False,
            )
            fig_priority.update_layout(
                showlegend=False,
                xaxis_title="Priority Level",
                yaxis_title="Number of Reviews",
                margin=dict(t=25, b=20),
                bargap=0.35,
            )
            st.plotly_chart(style_fig(fig_priority), width="stretch")

    with right:
        with st.container(border=True):
            st.markdown("**Sentiment Distribution**")

            sentiment_counts = (
                app_data["predicted_sentiment"]
                .value_counts()
                .rename_axis("Sentiment")
                .reset_index(name="Reviews")
            )

            fig_sentiment = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Reviews",
                hole=0.6,
                color="Sentiment",
                color_discrete_map=SENTIMENT_COLORS,
            )
            fig_sentiment.update_traces(
                marker=dict(line=dict(color=palette()["card"], width=3)),
                textinfo="percent",
                textfont_size=14,
            )
            fig_sentiment.update_layout(
                margin=dict(t=25, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, x=0.2),
            )
            st.plotly_chart(style_fig(fig_sentiment), width="stretch")

    # ---------------- Issue analysis ----------------
    st.divider()
    st.subheader("Most Reported Issues")

    issue_data = app_data[
        app_data["display_issue_category"].str.lower() != "no_issue"
    ].copy()

    if issue_data.empty:
        st.info("No reported issues were found.")
        return

    issue_stats = (
        issue_data.groupby("display_issue_category")
        .agg(
            Reviews=("review", "size"),
            Urgent=(
                "inspection_priority",
                lambda s: int(s.isin(["CRITICAL", "HIGH"]).sum()),
            ),
        )
        .reset_index()
        .rename(columns={"display_issue_category": "Category"})
    )

    issue_stats["Display Category"] = issue_stats["Category"].apply(readable_category)
    issue_stats["Percentage"] = (
        issue_stats["Reviews"] / total_reviews * 100 if total_reviews else 0
    )

    chart_data = issue_stats.sort_values("Reviews", ascending=False).head(10)

    with st.container(border=True):
        issue_chart = px.bar(
            chart_data.sort_values("Reviews"),
            x="Reviews",
            y="Display Category",
            orientation="h",
            text="Reviews",
            color="Reviews",
            color_continuous_scale=["#B9E6DF", "#2BA89A", "#0F766E"],
        )
        issue_chart.update_traces(
            textposition="outside",
            marker_line_width=0,
            cliponaxis=False,
        )
        issue_chart.update_layout(
            xaxis_title="Number of Reviews",
            yaxis_title="",
            margin=dict(t=20, b=20),
            coloraxis_showscale=False,
            bargap=0.3,
        )
        st.plotly_chart(style_fig(issue_chart), width="stretch")

    # ---------------- Suggestions ----------------
    st.divider()
    st.subheader("Suggested Improvements")

    st.caption(
        "Recommendations are rule-based templates linked to issue categories. "
        "Issues are ranked by the number of Critical and High reviews first, "
        "then by total reviews. Percentages use all reviews of this app."
    )

    ranked = issue_stats.sort_values(
        ["Urgent", "Reviews"], ascending=False
    ).head(5)

    for _, row in ranked.iterrows():
        category = row["Category"]
        key = category_key(category)
        count = int(row["Reviews"])
        urgent_count = int(row["Urgent"])
        percentage = row["Percentage"]

        title = (
            f"{readable_category(category)} — {count} reviews "
            f"({percentage:.1f}%), {urgent_count} critical/high"
        )

        with st.expander(title):
            st.markdown("**Recommended action**")
            st.write(SUGGESTIONS.get(key, SUGGESTIONS["other"]))

            if key in WEAK_CATEGORIES:
                st.warning(
                    "The issue classifier had limited training data for this "
                    "category, so please verify these reviews manually before acting."
                )

            examples = (
                issue_data[issue_data["display_issue_category"] == category]
                .sort_values("priority_score", ascending=False)["review"]
                .head(2)
            )

            st.markdown("**Example user complaints (highest priority first)**")
            for example in examples:
                st.info(str(example)[:500])


# ==================================================
# REVIEW EXPLORER
# ==================================================

def render_explorer(app_data, selected_app):
    st.subheader("Review Explorer")
    st.caption(
        "Search and filter all reviews of the selected application. "
        "By default only Critical and High reviews are shown."
    )

    with st.container(border=True):
        col1, col2 = st.columns(2)

        with col1:
            selected_priorities = st.multiselect(
                "Priority", PRIORITY_ORDER, default=["CRITICAL", "HIGH"]
            )

        with col2:
            available_categories = sorted(app_data["display_issue_category"].unique())
            selected_categories = st.multiselect("Issue Category", available_categories)

        col3, col4 = st.columns([2, 1])

        with col3:
            search_text = st.text_input(
                "Search review text", placeholder="Enter a word or phrase..."
            )

        with col4:
            reliable_filter = st.selectbox(
                "Prediction reliability",
                ["All predictions", "Reliable only", "Needs additional attention"],
            )

    filtered = app_data[app_data["inspection_priority"].isin(selected_priorities)]

    if selected_categories:
        filtered = filtered[filtered["display_issue_category"].isin(selected_categories)]

    if search_text:
        filtered = filtered[
            filtered["review"].str.contains(
                search_text, case=False, na=False, regex=False
            )
        ]

    if reliable_filter == "Reliable only":
        filtered = filtered[filtered["is_reliable"]]
    elif reliable_filter == "Needs additional attention":
        filtered = filtered[~filtered["is_reliable"]]

    filtered = filtered.sort_values("priority_score", ascending=False)

    st.caption(f"Showing {len(filtered):,} matching reviews")

    if filtered.empty:
        st.info("No reviews match the selected filters.")
        return

    view = filtered[
        [
            "review",
            "rating",
            "predicted_sentiment",
            "display_issue_category",
            "inspection_priority",
            "priority_score",
            "predicted_inconsistency",
            "is_reliable",
            "inspection_reason",
        ]
    ].copy()

    view["display_issue_category"] = view["display_issue_category"].apply(
        readable_category
    )

    view = view.rename(
        columns={
            "review": "User Review",
            "rating": "Rating",
            "predicted_sentiment": "Sentiment",
            "display_issue_category": "Issue Category",
            "inspection_priority": "Priority",
            "priority_score": "Priority Score",
            "predicted_inconsistency": "Possible Mismatch",
            "is_reliable": "Reliable Prediction",
            "inspection_reason": "Priority Explanation",
        }
    )

    st.dataframe(
        view,
        width="stretch",
        hide_index=True,
        height=450,
        column_config={
            "User Review": st.column_config.TextColumn(width="large"),
            "Priority Explanation": st.column_config.TextColumn(width="large"),
            "Priority Score": st.column_config.NumberColumn(format="%.4f"),
            "Possible Mismatch": st.column_config.CheckboxColumn(),
            "Reliable Prediction": st.column_config.CheckboxColumn(),
        },
    )

    st.download_button(
        "⬇️ Download Filtered Reviews",
        data=view.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{selected_app}_inspection_reviews.csv",
        mime="text/csv",
    )


# ==================================================
# ALL APPS COMPARISON
# ==================================================

def render_comparison(data):
    st.subheader("All Applications at a Glance")
    st.caption(
        "One row per application. Sort by any column to find the apps "
        "that need the most attention."
    )

    rows = []
    for app, group in data.groupby("app_name"):
        total = len(group)
        critical = int((group["inspection_priority"] == "CRITICAL").sum())
        high = int((group["inspection_priority"] == "HIGH").sum())
        rows.append(
            {
                "Application": app,
                "Reviews": total,
                "Critical": critical,
                "High": high,
                "Critical + High (%)": (critical + high) / total * 100,
                "Possible Mismatch (%)": group["predicted_inconsistency"].mean() * 100,
                "Low-Confidence (%)": (~group["is_reliable"]).mean() * 100,
                "Top Issue": top_issue_name(group),
            }
        )

    comparison = pd.DataFrame(rows).sort_values("Critical + High (%)", ascending=False)

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True,
        column_config={
            "Critical + High (%)": st.column_config.NumberColumn(format="%.1f"),
            "Possible Mismatch (%)": st.column_config.NumberColumn(format="%.1f"),
            "Low-Confidence (%)": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    st.write("")
    with st.container(border=True):
        sorted_comparison = comparison.sort_values("Critical + High (%)")
        chart = px.bar(
            sorted_comparison,
            x="Critical + High (%)",
            y="Application",
            orientation="h",
            text=sorted_comparison["Critical + High (%)"].round(1),
            color="Critical + High (%)",
            color_continuous_scale=["#FDE2C4", "#F5902E", "#E5484D"],
        )
        chart.update_traces(
            textposition="outside",
            marker_line_width=0,
            cliponaxis=False,
        )
        chart.update_layout(
            xaxis_title="Share of Critical + High reviews (%)",
            yaxis_title="",
            margin=dict(t=20, b=20),
            coloraxis_showscale=False,
            bargap=0.3,
        )
        st.plotly_chart(style_fig(chart), width="stretch")


# ==================================================
# SIDEBAR: UPLOAD OF NEW REVIEWS
# ==================================================

def render_upload_section():
    st.sidebar.divider()
    st.sidebar.markdown("**Add new reviews**")
    st.sidebar.caption(
        "Upload a CSV that was already scored by the pipeline, with the same "
        "columns as final_checklist_v6.csv. New rows are added to the "
        "existing data for this session only."
    )

    uploaded = st.sidebar.file_uploader("Scored reviews CSV", type="csv")

    if uploaded is not None:
        try:
            new_df = pd.read_csv(uploaded)
            prepare_data(new_df)  # validation only
            st.session_state["uploaded_data"] = new_df
            st.sidebar.success(f"Added {len(new_df):,} rows.")
        except Exception as error:
            st.sidebar.error(f"Could not use this file: {error}")

    if st.session_state.get("uploaded_data") is not None:
        if st.sidebar.button("Remove uploaded data"):
            del st.session_state["uploaded_data"]
            st.rerun()


# ==================================================
# MAIN
# ==================================================

inject_css()

try:
    data = get_data()
except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()

st.markdown(
    """
    <div class="hero">
        <h1>📊 Developer Inspection Dashboard</h1>
        <p class="lead">Understand user complaints, identify critical problems and
        prioritize areas requiring developer attention.</p>
        <span class="tag">Mobile application review analysis | Powered by the existing NLP pipeline</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Application")
app_names = sorted(data["app_name"].dropna().unique())
selected_app = st.sidebar.selectbox("Select application", app_names)

render_upload_section()

st.sidebar.divider()
with st.sidebar.expander("About this dashboard"):
    st.write(
        "This dashboard presents the outputs of the NLP pipeline: sentiment "
        "classification, issue categorization, rating–text mismatch "
        "detection and developer inspection prioritization."
    )
    st.write(
        "Improvement suggestions are rule-based templates linked to issue "
        "categories. They are starting points for investigation, not "
        "confirmed root causes."
    )
    st.write(f"Dataset: {DATA_FILE.name} ({len(data):,} reviews, {len(app_names)} apps)")

app_data = data[data["app_name"] == selected_app].copy()

tab_app, tab_explorer, tab_all = st.tabs(
    ["App Dashboard", "Review Explorer", "All Apps Comparison"]
)

with tab_app:
    render_app_view(app_data, selected_app)

with tab_explorer:
    render_explorer(app_data, selected_app)

with tab_all:
    render_comparison(data)
