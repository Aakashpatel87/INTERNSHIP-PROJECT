
import streamlit as st
import pandas as pd
import html
from transformers import pipeline

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Campus Newsletter Assistant",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

TOPICS = ["sports", "cultural", "academic", "technical"]

SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"
SUMMARY_REVISION = "refs/pr/18"
TOPIC_MODEL = "typeform/distilbert-base-uncased-mnli"

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f7f7ff 0%, #f0efff 100%);
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    background: linear-gradient(120deg, #21165f, #5140cb, #8065ed);
    padding: 36px 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(76, 56, 180, 0.20);
}

.hero h1 {
    font-size: 34px;
    font-weight: 800;
    color: white;
    margin: 8px 0;
}

.hero p {
    color: #e7e2ff;
    font-size: 15px;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #21165f;
    margin: 8px 0 14px 0;
}

.small-label {
    color: #77738f;
    font-size: 13px;
    font-weight: 500;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 17px;
    border: 1px solid #e8e4ff;
    box-shadow: 0 5px 18px rgba(45, 35, 100, 0.05);
    margin-bottom: 18px;
}

.info-card h3 {
    color: #30216e;
    font-size: 17px;
    margin-top: 0;
}

.info-card p {
    color: #68647e;
    font-size: 13px;
    line-height: 1.7;
}

.result-card {
    background: white;
    border: 1px solid #e6e0ff;
    border-radius: 18px;
    padding: 23px;
    box-shadow: 0 7px 24px rgba(45, 35, 100, 0.07);
    height: 100%;
}

.result-heading {
    color: #30216e;
    font-size: 19px;
    font-weight: 750;
    margin-bottom: 15px;
}

.summary-text {
    color: #45415e;
    font-size: 15px;
    line-height: 1.8;
}

.topic-pill {
    display: inline-block;
    background: #eeeaff;
    color: #5538cb;
    padding: 11px 20px;
    border-radius: 30px;
    font-weight: 750;
    font-size: 16px;
    margin: 10px 0;
}

.footer {
    text-align: center;
    color: #85819b;
    font-size: 12px;
    padding-top: 25px;
}

div[data-testid="stTextArea"] textarea {
    border: 1.5px solid #ded8f9;
    border-radius: 13px;
    background: #fcfbff;
    color: #29234d;
    font-size: 14px;
    line-height: 1.7;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #7056e8;
    box-shadow: 0 0 0 2px rgba(112,86,232,0.12);
}

div[data-testid="stButton"] button[kind="primary"] {
    background: linear-gradient(100deg, #5035c9, #8165ed);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 12px;
    font-weight: 700;
    min-height: 48px;
    box-shadow: 0 5px 14px rgba(83, 57, 195, 0.2);
}

div[data-testid="stButton"] button[kind="primary"]:hover {
    background: linear-gradient(100deg, #38229f, #684bd6);
    border: none;
    color: white;
}

div[data-testid="stSelectbox"] > div > div {
    border-radius: 10px;
    border-color: #ded8f9;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #e5e0fa;
}

@media (max-width: 700px) {
    .hero {
        padding: 25px 20px;
    }
    .hero h1 {
        font-size: 25px;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# AI MODELS
# --------------------------------------------------
@st.cache_resource(show_spinner="Loading AI models for the first time...")
def load_models():
    summarizer = pipeline(
        "summarization",
        model=SUMMARY_MODEL,
        revision=SUMMARY_REVISION
    )

    classifier = pipeline(
        "zero-shot-classification",
        model=TOPIC_MODEL
    )

    return summarizer, classifier


# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------
def word_count(text):
    return len(text.split())


def process_report(text, summarizer, classifier):

    words = text.split()

    if len(words) > 300:
        text = " ".join(words[:300])

    summary = summarizer(
        text,
        max_length=90,
        min_length=35,
        do_sample=False,
        truncation=True
    )[0]["summary_text"].strip()

    topic_result = classifier(
        text,
        candidate_labels=TOPICS,
        multi_label=False
    )

    topic = topic_result["labels"][0]
    confidence = float(topic_result["scores"][0])

    return summary, topic, confidence


# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ AI POWERED CAMPUS TOOL</div>
    <h1>📰 Campus Newsletter Assistant</h1>
    <p>
        Transform lengthy college event reports into clear,
        engaging newsletter summaries with intelligent topic detection.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MAIN LAYOUT
# --------------------------------------------------
left, right = st.columns([1.55, 0.85], gap="large")

# Load sample dataset
try:
    sample_df = pd.read_csv("data/newsletter_reports.csv")
except FileNotFoundError:
    sample_df = pd.DataFrame()


sample_text = ""

with left:

    st.markdown(
        '<div class="section-title">✍️ Create Newsletter Summary</div>',
        unsafe_allow_html=True
    )

    if not sample_df.empty and {
        "id", "title", "report"
    }.issubset(sample_df.columns):

        options = ["Write or paste my own report"] + [
            f'{row["id"]}. {row["title"]}'
            for _, row in sample_df.iterrows()
        ]

        selected = st.selectbox(
            "Choose a sample report",
            options
        )

        if selected != options[0]:
            index = options.index(selected) - 1
            sample_text = str(
                sample_df.iloc[index]["report"]
            )

    st.markdown(
        '<div class="small-label">EVENT REPORT</div>',
        unsafe_allow_html=True
    )

    report = st.text_area(
        "Event report",
        value=sample_text,
        height=270,
        placeholder="Paste your college event report here (150–300 words)...",
        label_visibility="collapsed"
    )

    count = word_count(report)

    col_a, col_b = st.columns(2)

    with col_a:
        st.caption(f"📝 Word count: **{count}**")

    with col_b:
        st.caption("Recommended: 150–300 words")

    if count > 300:
        st.warning(
            "Only the first 300 words will be processed."
        )

    generate = st.button(
        "✨  Summarise and Tag Report",
        type="primary",
        use_container_width=True
    )


with right:

    st.markdown("""
    <div class="info-card">
        <h3>💡 What does this project do?</h3>
        <p>
        This application uses pretrained transformer models
        to convert long college event reports into short
        newsletter summaries.
        </p>
        <p>
        It also automatically identifies the most suitable
        topic using zero-shot classification.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h3>🎯 Available Categories</h3>
        <p>🏆 Sports</p>
        <p>🎭 Cultural</p>
        <p>🎓 Academic</p>
        <p>⚙️ Technical</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h3>⚡ How it works</h3>
        <p>01 — Enter your event report</p>
        <p>02 — AI generates a short summary</p>
        <p>03 — AI predicts the topic</p>
        <p>04 — Review your newsletter result</p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# PROCESS REPORT
# --------------------------------------------------
if generate:

    if not report.strip():
        st.warning("Please paste an event report first.")

    elif count < 40:
        st.warning(
            "Please enter a longer report so the summary can be meaningful."
        )

    else:
        try:
            summarizer, classifier = load_models()

            with st.spinner(
                "🤖 AI is reading your report and preparing the results..."
            ):
                summary, topic, confidence = process_report(
                    report,
                    summarizer,
                    classifier
                )

            st.session_state["newsletter_result"] = {
                "summary": summary,
                "topic": topic,
                "confidence": confidence,
                "original_count": count
            }

        except Exception as e:
            st.error(
                "The app could not process the report. Please try again."
            )
            st.code(str(e))


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------
if "newsletter_result" in st.session_state:

    result = st.session_state["newsletter_result"]

    st.divider()

    st.markdown(
        '<div class="section-title">✨ AI Generated Results</div>',
        unsafe_allow_html=True
    )

    summary, topic, confidence, original_count = (
        result["summary"],
        result["topic"],
        result["confidence"],
        result["original_count"]
    )

    category_icons = {
        "sports": "🏆",
        "cultural": "🎭",
        "academic": "🎓",
        "technical": "⚙️"
    }

    c1, c2 = st.columns([1.45, 0.85], gap="large")

    with c1:

        safe_summary = html.escape(summary)

        st.markdown(f"""
        <div class="result-card">
            <div class="result-heading">📄 Short Summary</div>
            <div class="summary-text">{safe_summary}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        icon = category_icons.get(topic, "📌")

        st.markdown(f"""
        <div class="result-card">
            <div class="result-heading">🏷️ Suggested Topic</div>
            <div class="topic-pill">
                {icon} {topic.title()}
            </div>
            <p style="color:#77738f; font-size:13px;">
                AI classification confidence
            </p>
            <h2 style="color:#5035c9;">
                {confidence:.1%}
            </h2>
        </div>
        """, unsafe_allow_html=True)

        st.progress(confidence)

    st.markdown("")

    st.info(
        "🔍 Please verify the summary against the original report "
        "before publishing. AI-generated summaries may omit details."
    )

    summary_words = word_count(summary)

    st.caption(
        f"Original report: {original_count} words  |  "
        f"Generated summary: {summary_words} words"
    )

    st.download_button(
        "⬇️ Download Newsletter Summary",
        data=(
            f"Campus Newsletter Assistant\n\n"
            f"Summary:\n{summary}\n\n"
            f"Suggested Topic: {topic.title()}\n"
            f"Confidence: {confidence:.1%}\n"
        ),
        file_name="campus_newsletter_summary.txt",
        mime="text/plain",
        use_container_width=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("""
<div class="footer">
    <hr>
    BCA Semester 1 &nbsp;•&nbsp; Group 4
    &nbsp;•&nbsp; NLP and Transformers
    &nbsp;•&nbsp; News Summary and Topic Tags
    <br><br>
    Made with ❤️ using Python, Streamlit and Transformers
</div>
""", unsafe_allow_html=True)
