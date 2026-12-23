import streamlit as st
import pandas as pd
from transformers import pipeline

st.set_page_config(page_title="Campus Newsletter Assistant", page_icon="📰", layout="centered")

TOPICS = ["sports", "cultural", "academic", "technical"]
SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"
TOPIC_MODEL = "facebook/bart-large-mnli"

@st.cache_resource(show_spinner="Loading AI models for the first time...")
def load_models():
    summarizer = pipeline("summarization", model=SUMMARY_MODEL)
    classifier = pipeline("zero-shot-classification", model=TOPIC_MODEL)
    return summarizer, classifier

def word_count(text):
    return len(text.split())

def process_report(text, summarizer, classifier):
    # Keep the input within a practical size for the demo.
    words = text.split()
    if len(words) > 300:
        text = " ".join(words[:300])

    result = summarizer(
        text,
        max_length=90,
        min_length=35,
        do_sample=False,
        truncation=True
    )[0]["summary_text"]

    topic_result = classifier(text, candidate_labels=TOPICS, multi_label=False)
    topic = topic_result["labels"][0]
    confidence = float(topic_result["scores"][0])
    return result, topic, confidence

st.title("📰 Campus Newsletter Assistant")
st.write("Turn a long college event report into a short newsletter item and suggest its topic.")

with st.expander("What does this project do?"):
    st.write(
        "This app uses a pretrained transformer to summarise an event report "
        "and zero-shot classification to select one topic: sports, cultural, "
        "academic or technical. It does not train a model on real student data."
    )

st.info("Paste a report of about 150–300 words. Use reports written by your team or fictional reports.")

try:
    sample_df = pd.read_csv("data/newsletter_reports.csv")
except FileNotFoundError:
    sample_df = pd.DataFrame()

sample_text = ""
if not sample_df.empty:
    options = ["Write or paste my own report"] + [
        f'{row["id"]}. {row["title"]}' for _, row in sample_df.iterrows()
    ]
    selected = st.selectbox("Try one of the 12 sample reports", options)
    if selected != options[0]:
        selected_id = int(selected.split(".", 1)[0])
        sample_text = sample_df.loc[sample_df["id"] == selected_id, "report"].iloc[0]

report = st.text_area(
    "Event report",
    value=sample_text,
    height=260,
    placeholder="Paste your college event report here..."
)
count = word_count(report) if report.strip() else 0
st.caption(f"Word count: {count} | The project brief recommends 150–300 words.")

if st.button("Summarise and tag", type="primary", use_container_width=True):
    if not report.strip():
        st.warning("Please paste an event report first.")
    elif count < 40:
        st.warning("Please enter a longer report so the summary can be meaningful.")
    else:
        summarizer, classifier = load_models()
        with st.spinner("Reading the report and preparing the newsletter item..."):
            summary, topic, confidence = process_report(report, summarizer, classifier)
        st.subheader("Short summary")
        st.write(summary)
        st.subheader("Suggested topic")
        st.write(f"**{topic.title()}** — confidence: {confidence:.1%}")
        st.warning("Check facts before publishing. Always compare the summary with the original report.")
        st.caption(f"Summary/report word ratio: {word_count(summary) / max(count, 1):.2f}")

st.divider()
st.caption("BCA Semester 1 • Group 4 • NLP and Transformers • News Summary and Topic Tags")
