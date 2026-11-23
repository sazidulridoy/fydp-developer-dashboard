
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import re
from google import genai

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Developer Inspection Dashboard",
    page_icon="📊",
    layout="wide"
)

DATA_FILE = Path(__file__).parent / "final_checklist_v6.csv"

PRIORITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]

PRIORITY_COLORS = {
    "CRITICAL": "#D9534F",
    "HIGH": "#E58A36",
    "MEDIUM": "#D6B94C",
    "LOW": "#479B78"
}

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
    )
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
    "other": "Other"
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
        category.replace("_", " ").title()
    )


def normalize_flag(value):
    if pd.isna(value):
        return False

    if isinstance(value, (int, float)):
        return value != 0

    return str(value).strip().lower() in [
        "yes", "true", "1", "1.0"
    ]

# ==================================================
# GEMINI AI RECOMMENDATION
# ==================================================

def redact_review(text):
    """Remove common personal contact details from review examples."""
    text = str(text)

    # Mask email addresses
    text = re.sub(
        r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b',
        '[EMAIL]',
        text
    )

    # Mask phone-like numbers
    text = re.sub(
        r'(?<!\w)(?:\+?\d[\d\s-]{7,}\d)(?!\w)',
        '[PHONE/NUMBER]',
        text
    )

    return text[:500]


def generate_ai_recommendations(prompt):
    """Generate recommendations using Gemini with automatic retries."""

    import time

    api_key = st.secrets.get("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is missing from Streamlit Secrets.")

    client = genai.Client(api_key=api_key)

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            return response.text

        except Exception as error:
            error_message = str(error)

            if ("503" in error_message or "429" in error_message) and attempt < 2:
                time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(
                    "Gemini is temporarily unavailable or its quota is exhausted. "
                    "Please try again later. Your existing analysis is unchanged."
                ) from error

# ==================================================
# LOAD DATA
# ==================================================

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

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["priority_score"] = pd.to_numeric(
        df["priority_score"],
        errors="coerce"
    )

    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce"
    )

    df["predicted_inconsistency"] = (
        df["predicted_inconsistency"]
        .apply(normalize_flag)
    )

    df["is_reliable"] = (
        df["is_reliable"]
        .apply(normalize_flag)
    )

    df["inspection_priority"] = (
        df["inspection_priority"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    df["display_issue_category"] = (
        df["display_issue_category"]
        .fillna("Unknown")
        .astype(str)
    )

    return df


try:
    data = load_data()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()


# ==================================================
# HEADER
# ==================================================

st.title("📊 Developer Inspection Dashboard")

st.markdown(
    "Understand user complaints, identify critical problems "
    "and prioritize areas requiring developer attention."
)

st.caption(
    "Mobile application review analysis | "
    "Powered by the existing NLP pipeline"
)

st.divider()


# ==================================================
# APPLICATION SELECTION
# ==================================================

app_names = sorted(
    data["app_name"].dropna().unique()
)

selected_app = st.selectbox(
    "Select Application",
    app_names
)

app_data = data[
    data["app_name"] == selected_app
].copy()

total_reviews = len(app_data)

st.caption(
    f"Analysis based on {total_reviews:,} available reviews "
    f"for {selected_app}."
)

st.divider()


# ==================================================
# APPLICATION OVERVIEW
# ==================================================

st.subheader("Application Overview")

priority_counts = (
    app_data["inspection_priority"]
    .value_counts()
    .reindex(PRIORITY_ORDER, fill_value=0)
)

critical = int(priority_counts["CRITICAL"])
high = int(priority_counts["HIGH"])
medium = int(priority_counts["MEDIUM"])
low = int(priority_counts["LOW"])

inconsistent_count = int(
    app_data["predicted_inconsistency"].sum()
)

inconsistency_rate = (
    inconsistent_count / total_reviews * 100
    if total_reviews else 0
)

metric_cols = st.columns(6)

metric_values = [
    ("Total Reviews", total_reviews),
    ("Critical", critical),
    ("High", high),
    ("Medium", medium),
    ("Low", low),
    ("Inconsistent", f"{inconsistency_rate:.1f}%")
]

for col, (label, value) in zip(
    metric_cols, metric_values
):
    col.metric(label, value)


# ==================================================
# CHARTS
# ==================================================

st.divider()

st.subheader("Review Analysis")

left, right = st.columns(2)

with left:

    st.markdown("**Inspection Priority Distribution**")

    priority_chart = pd.DataFrame({
        "Priority": PRIORITY_ORDER,
        "Reviews": [
            int(priority_counts[p])
            for p in PRIORITY_ORDER
        ]
    })

    fig_priority = px.bar(
        priority_chart,
        x="Priority",
        y="Reviews",
        color="Priority",
        color_discrete_map=PRIORITY_COLORS,
        category_orders={
            "Priority": PRIORITY_ORDER
        },
        text="Reviews"
    )

    fig_priority.update_layout(
        showlegend=False,
        xaxis_title="Priority Level",
        yaxis_title="Number of Reviews",
        margin=dict(t=25, b=20)
    )

    st.plotly_chart(
        fig_priority,
        use_container_width=True
    )


with right:

    st.markdown("**Sentiment Distribution**")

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
        hole=0.55,
        color="Sentiment",
        color_discrete_map={
            "positive": "#1976D2",
            "negative": "#75B8E8",
            "neutral": "#E65B5B"
        }
    )

    fig_sentiment.update_layout(
        margin=dict(t=25, b=20)
    )

    st.plotly_chart(
        fig_sentiment,
        use_container_width=True
    )


# ==================================================
# ISSUE ANALYSIS
# ==================================================

st.divider()

st.subheader("Most Reported Issues")

issue_data = app_data[
    app_data["display_issue_category"].str.lower()
    != "no_issue"
].copy()

issue_counts = (
    issue_data["display_issue_category"]
    .value_counts()
    .head(10)
    .reset_index()
)

issue_counts.columns = [
    "Category",
    "Reviews"
]

if not issue_counts.empty:

    issue_counts["Display Category"] = (
        issue_counts["Category"]
        .apply(readable_category)
    )

    issue_counts["Percentage"] = (
        issue_counts["Reviews"] / total_reviews * 100
    )

    issue_chart = px.bar(
        issue_counts.sort_values("Reviews"),
        x="Reviews",
        y="Display Category",
        orientation="h",
        text="Reviews"
    )

    issue_chart.update_layout(
        xaxis_title="Number of Reviews",
        yaxis_title="",
        margin=dict(t=20, b=20)
    )

    st.plotly_chart(
        issue_chart,
        use_container_width=True
    )

    st.caption(
        "Percentages in the improvement section are calculated "
        "using the total reviews for the selected application."
    )

else:

    st.info("No reported issues were found.")


# ==================================================
# SUGGESTED IMPROVEMENTS
# ==================================================

st.divider()

st.subheader("Suggested Improvements")

st.caption(
    "Recommendations are rule-based and linked to the "
    "most frequently reported issue categories."
)

if not issue_counts.empty:

    for _, row in issue_counts.head(5).iterrows():

        category = row["Category"]
        display_name = readable_category(category)

        count = int(row["Reviews"])

        percentage = (
            count / total_reviews * 100
            if total_reviews else 0
        )

        category_key = category.lower().split(" (")[0]

        suggestion = SUGGESTIONS.get(
            category_key,
            SUGGESTIONS["other"]
        )

        with st.expander(
            f"{display_name} — {count} reviews ({percentage:.1f}%)"
        ):

            st.markdown("**Recommended action**")

            st.write(suggestion)

            examples = issue_data[
                issue_data["display_issue_category"] == category
            ]["review"].dropna().head(2)

            st.markdown("**Example user complaints**")

            if not examples.empty:

                for example in examples:
                    st.info(str(example))

            else:
                st.write("No example reviews available.")

else:

    st.info("No improvement suggestions are available.")

if False:
    # ==================================================
    # AI-GENERATED IMPROVEMENT SUGGESTIONS
    # ==================================================
    
    st.divider()
    
    st.subheader("🤖 AI-Generated Improvement Suggestions")
    
    st.caption(
        "Gemini analyzes the selected application's review statistics "
        "and representative complaints to generate recommendations."
    )
    
    # Prepare evidence from the selected application
    top_issues = issue_counts.head(5)
    
    ai_issue_evidence = []
    
    for _, row in top_issues.iterrows():
    
        category = row["Category"]
    
        examples = issue_data[
            issue_data["display_issue_category"] == category
        ].sort_values(
            "priority_score",
            ascending=False
        )["review"].dropna().head(2)
    
        ai_issue_evidence.append({
            "issue": readable_category(category),
            "review_count": int(row["Reviews"]),
            "percentage_of_app_reviews": round(
                int(row["Reviews"]) / total_reviews * 100, 2
            ) if total_reviews else 0,
            "representative_reviews": [
                redact_review(review) for review in examples
            ]
        })
    
    ai_evidence = {
        "application": selected_app,
        "total_reviews": total_reviews,
        "priority_distribution": {
            priority: int(priority_counts[priority])
            for priority in PRIORITY_ORDER
        },
        "inconsistent_reviews": inconsistent_count,
        "sentiment_distribution": {
            str(key): int(value)
            for key, value in app_data[
                "predicted_sentiment"
            ].value_counts().items()
        },
        "top_issues": ai_issue_evidence
    }
    
    col_ai1, col_ai2 = st.columns(2)
    
    with col_ai1:
    
        if st.button(
            "Generate App Improvement Plan",
            use_container_width=True
        ):
    
            prompt = f"""
    You are an experienced mobile application improvement analyst.
    
    Analyze the following real review-analysis evidence.
    
    EVIDENCE:
    {ai_evidence}
    
    Create an overall improvement plan for this application.
    
    Include:
    1. Main problems supported by the data.
    2. Three to five prioritized improvement actions.
    3. Why each action matters, using the supplied evidence.
    4. Practical steps developers can investigate.
    5. A short concluding recommendation.
    
    Rules:
    - Use only the supplied evidence.
    - Do not invent technical root causes or statistics.
    - Clearly distinguish observed evidence from possible explanations.
    - Treat recommendations as suggestions for developer investigation.
    - Do not change or reinterpret the original NLP predictions.
    """
    
            with st.spinner("Gemini is analyzing the application..."):
    
                try:
                    result = generate_ai_recommendations(prompt)
    
                    st.session_state[
                        f"ai_app_plan_{selected_app}"
                    ] = result
    
                except Exception as error:
    
                    st.error(f"AI generation failed: {error}")
    
        app_plan = st.session_state.get(
            f"ai_app_plan_{selected_app}"
        )
    
        if app_plan:
            st.markdown("### AI App Improvement Plan")
            st.markdown(app_plan)
    
    
    with col_ai2:
    
        if st.button(
            "Generate Issue Recommendations",
            use_container_width=True
        ):
    
            prompt = f"""
    You are a mobile application issue-analysis expert.
    
    Analyze these issue categories and representative user complaints.
    
    APPLICATION: {selected_app}
    
    ISSUE EVIDENCE:
    {ai_issue_evidence}
    
    For each supplied issue category:
    1. Explain the problem indicated by the reviews.
    2. Suggest two or three specific actions developers can investigate.
    3. Explain which review evidence supports those actions.
    
    Rules:
    - Cover only the supplied issue categories.
    - Use actual evidence from the supplied reviews.
    - Do not invent technical causes or facts.
    - Label uncertain explanations as possibilities.
    - Do not change the original issue classifications.
    """
    
            with st.spinner("Gemini is analyzing the reported issues..."):
    
                try:
                    result = generate_ai_recommendations(prompt)
    
                    st.session_state[
                        f"ai_issue_plan_{selected_app}"
                    ] = result
    
                except Exception as error:
    
                    st.error(f"AI generation failed: {error}")
    
        issue_plan = st.session_state.get(
            f"ai_issue_plan_{selected_app}"
        )
    
        if issue_plan:
            st.markdown("### AI Issue Recommendations")
            st.markdown(issue_plan)


# ==================================================
# PRIORITY INSPECTION
# ==================================================

st.divider()

st.subheader("Priority Inspection")

st.markdown(
    "Focus on reviews requiring immediate or further developer attention."
)

priority_tabs = st.tabs(PRIORITY_ORDER)

for tab, priority in zip(
    priority_tabs, PRIORITY_ORDER
):

    with tab:

        priority_data = app_data[
            app_data["inspection_priority"] == priority
        ].copy()

        priority_data = priority_data.sort_values(
            "priority_score",
            ascending=False
        )

        st.metric(
            f"{priority.title()} Reviews",
            len(priority_data)
        )

        if not priority_data.empty:

            preview_columns = [
                "review",
                "rating",
                "display_issue_category",
                "predicted_sentiment",
                "priority_score",
                "inspection_reason",
                "predicted_inconsistency",
                "is_reliable"
            ]

            st.dataframe(
                priority_data[preview_columns],
                use_container_width=True,
                hide_index=True,
                height=400,
                column_config={
                    "review": st.column_config.TextColumn(
                        "User Review",
                        width="large"
                    ),
                    "inspection_reason": st.column_config.TextColumn(
                        "Priority Explanation",
                        width="large"
                    ),
                    "priority_score": st.column_config.NumberColumn(
                        "Priority Score",
                        format="%.4f"
                    ),
                    "predicted_inconsistency": st.column_config.CheckboxColumn(
                        "Inconsistent"
                    ),
                    "is_reliable": st.column_config.CheckboxColumn(
                        "Reliable Prediction"
                    )
                }
            )

        else:

            st.info(
                f"No {priority.lower()} priority reviews "
                "for this application."
            )


# ==================================================
# REVIEW EXPLORER
# ==================================================

st.divider()

st.subheader("Review Explorer")

st.caption(
    "Search and filter the complete review collection "
    "for the selected application."
)

filter_col1, filter_col2 = st.columns(2)

with filter_col1:

    selected_priorities = st.multiselect(
        "Priority",
        PRIORITY_ORDER,
        default=PRIORITY_ORDER
    )

with filter_col2:

    available_categories = sorted(
        app_data["display_issue_category"].unique()
    )

    selected_categories = st.multiselect(
        "Issue Category",
        available_categories
    )

search_text = st.text_input(
    "Search review text",
    placeholder="Enter a word or phrase..."
)

reliable_filter = st.selectbox(
    "Prediction reliability",
    [
        "All predictions",
        "Reliable only",
        "Needs additional attention"
    ]
)

filtered = app_data.copy()

filtered = filtered[
    filtered["inspection_priority"].isin(
        selected_priorities
    )
]

if selected_categories:

    filtered = filtered[
        filtered["display_issue_category"].isin(
            selected_categories
        )
    ]

if search_text:

    filtered = filtered[
        filtered["review"]
        .fillna("")
        .str.contains(
            search_text,
            case=False,
            na=False
        )
    ]

if reliable_filter == "Reliable only":

    filtered = filtered[
        filtered["is_reliable"] == True
    ]

elif reliable_filter == "Needs additional attention":

    filtered = filtered[
        filtered["is_reliable"] == False
    ]

filtered = filtered.sort_values(
    "priority_score",
    ascending=False
)

st.caption(
    f"Showing {len(filtered):,} matching reviews"
)

if not filtered.empty:

    explorer_data = filtered[
        [
            "review",
            "rating",
            "predicted_sentiment",
            "display_issue_category",
            "inspection_priority",
            "priority_score",
            "predicted_inconsistency",
            "is_reliable",
            "inspection_reason"
        ]
    ].copy()

    explorer_data["display_issue_category"] = (
        explorer_data["display_issue_category"]
        .apply(readable_category)
    )

    explorer_data = explorer_data.rename(
        columns={
            "review": "User Review",
            "rating": "Rating",
            "predicted_sentiment": "Sentiment",
            "display_issue_category": "Issue Category",
            "inspection_priority": "Priority",
            "priority_score": "Priority Score",
            "predicted_inconsistency": "Inconsistent",
            "is_reliable": "Reliable Prediction",
            "inspection_reason": "Priority Explanation"
        }
    )

    st.dataframe(
        explorer_data,
        use_container_width=True,
        hide_index=True,
        height=450,
        column_config={
            "User Review": st.column_config.TextColumn(
                width="large"
            ),
            "Priority Explanation": st.column_config.TextColumn(
                width="large"
            ),
            "Priority Score": st.column_config.NumberColumn(
                format="%.4f"
            ),
            "Inconsistent": st.column_config.CheckboxColumn(),
            "Reliable Prediction": st.column_config.CheckboxColumn()
        }
    )

    download_data = filtered.copy()

    download_data["display_issue_category"] = (
        download_data["display_issue_category"]
        .apply(readable_category)
    )

    csv_file = download_data.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "⬇️ Download Filtered Reviews",
        data=csv_file,
        file_name=f"{selected_app}_inspection_reviews.csv",
        mime="text/csv"
    )

else:

    st.info("No reviews match the selected filters.")


# ==================================================
# DASHBOARD INFORMATION
# ==================================================

st.divider()

with st.expander("About This Dashboard"):

    st.write(
        "This dashboard presents the outputs of the existing "
        "NLP pipeline, including sentiment classification, "
        "issue categorization, inconsistency detection and "
        "developer inspection prioritization."
    )

    st.write(
    "The dashboard currently provides rule-based improvement "
    "recommendations based on identified issue categories and "
    "user feedback. AI-generated recommendations are considered "
    "a potential future enhancement."
    )

    st.write(
        f"Application: {selected_app}"
    )

    st.write(
        f"Reviews analyzed: {total_reviews:,}"
    )

    st.write(
        "Dataset: final_checklist_v6.csv"
    )
