
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Developer Inspection Dashboard",
    page_icon="📊",
    layout="wide"
)

DATA_FILE = Path(__file__).parent / "final_checklist_v6.csv"

PRIORITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

PRIORITY_COLORS = {
    "CRITICAL": "#DC6262",
    "HIGH": "#E69B45",
    "MEDIUM": "#D6B84C",
    "LOW": "#579D79"
}

SUGGESTIONS = {
    "performance": (
        "Investigate slow loading, app crashes and performance bottlenecks. "
        "Review startup time, memory usage and performance on low-end devices."
    ),
    "service_quality": (
        "Investigate recurring service failures and reliability problems. "
        "Review service logs and test the affected user workflows."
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
    )
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)

    required_columns = [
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
        "is_reliable"
    ]

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["priority_score"] = pd.to_numeric(
        df["priority_score"], errors="coerce"
    )

    df["predicted_inconsistency"] = pd.to_numeric(
        df["predicted_inconsistency"], errors="coerce"
    ).fillna(0)

    return df


try:
    data = load_data()
except FileNotFoundError:
    st.error(
        "Dataset not found. Please upload "
        "final_checklist_v6.csv to the repository."
    )
    st.stop()
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()


# --------------------------------------------------
# HEADER AND APP SELECTION
# --------------------------------------------------

st.title("📊 Developer Inspection Dashboard")

st.caption(
    "An interactive overview of mobile app reviews, "
    "detected issues and developer inspection priorities."
)

app_names = sorted(data["app_name"].dropna().unique())

selected_app = st.selectbox(
    "Select an application",
    app_names
)

app_data = data[data["app_name"] == selected_app].copy()

st.divider()


# --------------------------------------------------
# SUMMARY METRICS
# --------------------------------------------------

total_reviews = len(app_data)

priority_counts = (
    app_data["inspection_priority"]
    .value_counts()
    .reindex(PRIORITY_ORDER, fill_value=0)
)

inconsistent_count = int(
    app_data["predicted_inconsistency"].sum()
)

inconsistency_rate = (
    inconsistent_count / total_reviews * 100
    if total_reviews else 0
)

critical_count = int(priority_counts["CRITICAL"])
high_count = int(priority_counts["HIGH"])
medium_count = int(priority_counts["MEDIUM"])
low_count = int(priority_counts["LOW"])

st.subheader("Application Overview")

cols = st.columns(6)

metrics = [
    ("Total Reviews", total_reviews),
    ("Critical", critical_count),
    ("High", high_count),
    ("Medium", medium_count),
    ("Low", low_count),
    ("Inconsistent", f"{inconsistency_rate:.1f}%")
]

for col, (label, value) in zip(cols, metrics):
    col.metric(label, value)

st.divider()


# --------------------------------------------------
# CHARTS
# --------------------------------------------------

left, right = st.columns(2)

with left:
    st.subheader("Inspection Priority")

    priority_chart_data = pd.DataFrame({
        "Priority": PRIORITY_ORDER,
        "Reviews": [priority_counts[p] for p in PRIORITY_ORDER]
    })

    fig_priority = px.pie(
        priority_chart_data,
        names="Priority",
        values="Reviews",
        hole=0.55,
        color="Priority",
        color_discrete_map=PRIORITY_COLORS
    )

    fig_priority.update_layout(
        legend_title_text="Priority",
        margin=dict(t=20, b=20, l=10, r=10)
    )

    st.plotly_chart(fig_priority, use_container_width=True)

with right:
    st.subheader("Sentiment Distribution")

    sentiment_counts = (
        app_data["predicted_sentiment"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("Sentiment")
        .reset_index(name="Reviews")
    )

    fig_sentiment = px.pie(
        sentiment_counts,
        names="Sentiment",
        values="Reviews",
        hole=0.55
    )

    fig_sentiment.update_layout(
        margin=dict(t=20, b=20, l=10, r=10)
    )

    st.plotly_chart(fig_sentiment, use_container_width=True)


# --------------------------------------------------
# ISSUE ANALYSIS
# --------------------------------------------------

st.divider()
st.subheader("Most Reported Issues")

issue_data = app_data.copy()

issue_data["display_issue_category"] = (
    issue_data["display_issue_category"]
    .fillna("Unknown")
)

issue_data = issue_data[
    issue_data["display_issue_category"].str.lower() != "no_issue"
]

issue_counts = (
    issue_data["display_issue_category"]
    .value_counts()
    .head(10)
    .reset_index()
)

issue_counts.columns = ["Issue Category", "Reviews"]

if not issue_counts.empty:
    fig_issues = px.bar(
        issue_counts.sort_values("Reviews"),
        x="Reviews",
        y="Issue Category",
        orientation="h",
        text="Reviews"
    )

    fig_issues.update_layout(
        yaxis_title="",
        xaxis_title="Number of Reviews",
        margin=dict(t=20, b=20)
    )

    st.plotly_chart(fig_issues, use_container_width=True)
else:
    st.info("No issue categories were found for this application.")


# --------------------------------------------------
# DEVELOPER SUGGESTIONS
# --------------------------------------------------

st.divider()
st.subheader("Suggested Improvements")

if issue_counts.empty:
    st.info("No reported issues are available for suggestions.")
else:
    for _, row in issue_counts.head(5).iterrows():

        category = row["Issue Category"]
        count = int(row["Reviews"])

        share = (
            count / total_reviews * 100
            if total_reviews else 0
        )

        category_key = category.lower().split(" (")[0].strip()

        suggestion = SUGGESTIONS.get(
            category_key,
            SUGGESTIONS["other"]
        )

        with st.expander(
            f"{category} — {count} reviews ({share:.1f}%)"
        ):
            st.write(suggestion)

            examples = issue_data[
                issue_data["display_issue_category"] == category
            ]["review"].dropna().head(2)

            st.markdown("**Example user reviews:**")

            for example in examples:
                st.write(f"• {example}")


# --------------------------------------------------
# REVIEW INSPECTION
# --------------------------------------------------

st.divider()
st.subheader("Review Inspection")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    selected_priorities = st.multiselect(
        "Filter by priority",
        PRIORITY_ORDER,
        default=["CRITICAL", "HIGH"]
    )

with filter_col2:
    available_categories = sorted(
        app_data["display_issue_category"]
        .dropna()
        .unique()
    )

    selected_categories = st.multiselect(
        "Filter by issue category",
        available_categories
    )

filtered = app_data.copy()

if selected_priorities:
    filtered = filtered[
        filtered["inspection_priority"].isin(selected_priorities)
    ]
else:
    filtered = filtered.iloc[0:0]

if selected_categories:
    filtered = filtered[
        filtered["display_issue_category"].isin(selected_categories)
    ]

search_text = st.text_input("Search review text")

if search_text:
    filtered = filtered[
        filtered["review"]
        .fillna("")
        .str.contains(search_text, case=False, na=False)
    ]

st.caption(f"Showing {len(filtered)} matching reviews")

display_columns = [
    "review",
    "rating",
    "predicted_sentiment",
    "display_issue_category",
    "inspection_priority",
    "priority_score",
    "inspection_reason",
    "predicted_inconsistency",
    "is_reliable"
]

st.dataframe(
    filtered[display_columns].sort_values(
        "priority_score",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

csv_download = filtered[display_columns].to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download filtered reviews",
    data=csv_download,
    file_name=f"{selected_app}_inspection_reviews.csv",
    mime="text/csv"
)


# --------------------------------------------------
# DATA INFORMATION
# --------------------------------------------------

with st.expander("About this dashboard"):
    st.write(
        "This dashboard presents the results of the existing "
        "NLP pipeline and inspection priority engine. "
        "Improvement suggestions are rule-based recommendations "
        "associated with the reported issue categories. "
        "They are not automatically generated by a trained model."
    )

    st.write(f"Application: {selected_app}")
    st.write(f"Reviews analyzed: {total_reviews}")
    st.write("Source: final_checklist_v6.csv")
