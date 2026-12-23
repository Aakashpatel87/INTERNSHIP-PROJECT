# Group 4 — Campus Newsletter Assistant

**BCA Semester 1 ML Mini-Project**  
**Theme:** NLP and Transformers  
**Problem statement:** News summary and topic tags (Media)

## What the app does
- Accepts a college event report (recommended input: 150–300 words).
- Produces a short summary of about 2–3 sentences using a pretrained summarisation model.
- Predicts one topic: `sports`, `cultural`, `academic`, or `technical`.
- Displays the topic confidence and reminds the user to check facts before publishing.

## Project files
```text
group4_newsletter_project/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── newsletter_reports.csv
```

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment (recommended).
4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Start Streamlit:
   ```bash
   streamlit run app.py
   ```

The first run downloads the pretrained models, so it needs an internet connection and may take a few minutes.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload the complete contents of this folder.
2. In Streamlit Community Cloud, choose **Create app** and connect the repository.
3. Set the main file path to `app.py`.
4. Deploy. Keep `requirements.txt` and the `data` folder in the repository root structure shown above.

## Dataset
`data/newsletter_reports.csv` contains 12 fictional event reports. Each row has an ID, title, expected topic and report text. The reports are examples for classroom testing, not real news.

## Models
- Summarisation: `sshleifer/distilbart-cnn-12-6`
- Zero-shot topic classification: `facebook/bart-large-mnli`

These are pretrained models; this project does not train a transformer from scratch.

## Evaluation required by the project brief
For all 12 reports:
1. Compare each generated summary with its original report.
2. Have three people rate each summary from 1 to 5 for correctness, completeness and readability.
3. Compare the predicted topic with `true_topic` in the CSV and calculate topic accuracy.
4. Calculate summary length / report length.
5. Record any fact in a summary that is not supported by the original report. A made-up fact is a failure.

## Important limitation
The model output can be wrong or incomplete. Always verify names, dates, numbers and claims against the original report before publishing.
