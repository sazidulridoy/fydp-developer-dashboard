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
    "CRITICAL": "#D9534F",
    "HIGH": "#E58A36",
    "MEDIUM": "#D6B94C",
    "LOW": "#479B78",
}

SENTIMENT_COLORS = {
    "negative": "#D9534F",
    "neutral": "#9AA0A6",
    "positive": "#479B78",
}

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
        ("Total Reviews", f"{total_reviews:,}"),
        ("Critical", int(priority_counts["CRITICAL"])),
        ("High", int(priority_counts["HIGH"])),
        ("Medium", int(priority_counts["MEDIUM"])),
        ("Low", int(priority_counts["LOW"])),
        ("Possible Rating–Text Mismatch", f"{mismatch_rate:.1f}%"),
        ("Low-Confidence Predictions", f"{low_conf_rate:.1f}%"),
    ]

    for col, (label, value) in zip(st.columns(len(cards)), cards):
        col.metric(label, value)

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
        fig_priority.update_layout(
            showlegend=False,
            xaxis_title="Priority Level",
            yaxis_title="Number of Reviews",
            margin=dict(t=25, b=20),
        )
        st.plotly_chart(fig_priority, width="stretch")

    with right:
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
            hole=0.55,
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
        )
        fig_sentiment.update_layout(margin=dict(t=25, b=20))
        st.plotly_chart(fig_sentiment, width="stretch")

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

    issue_chart = px.bar(
        chart_data.sort_values("Reviews"),
        x="Reviews",
        y="Display Category",
        orientation="h",
        text="Reviews",
    )
    issue_chart.update_layout(
        xaxis_title="Number of Reviews",
        yaxis_title="",
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(issue_chart, width="stretch")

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

    col1, col2 = st.columns(2)

    with col1:
        selected_priorities = st.multiselect(
            "Priority", PRIORITY_ORDER, default=["CRITICAL", "HIGH"]
        )

    with col2:
        available_categories = sorted(app_data["display_issue_category"].unique())
        selected_categories = st.multiselect("Issue Category", available_categories)

    search_text = st.text_input(
        "Search review text", placeholder="Enter a word or phrase..."
    )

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

    chart = px.bar(
        comparison.sort_values("Critical + High (%)"),
        x="Critical + High (%)",
        y="Application",
        orientation="h",
        text=comparison.sort_values("Critical + High (%)")["Critical + High (%)"].round(1),
    )
    chart.update_layout(
        xaxis_title="Share of Critical + High reviews (%)",
        yaxis_title="",
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(chart, width="stretch")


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

try:
    data = get_data()
except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()

st.title("📊 Developer Inspection Dashboard")
st.markdown(
    "Understand user complaints, identify critical problems and prioritize "
    "areas requiring developer attention."
)
st.caption("Mobile application review analysis | Powered by the existing NLP pipeline")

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
