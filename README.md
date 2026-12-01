<div align="center">

# The Data-Driven Social Engagement Initiative

### An analytics platform for understanding content performance, audience relatability, and emerging topic opportunities.

[!\[Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[!\[Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[!\[Pandas](https://img.shields.io/badge/Data-Pandas-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[!\[scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[!\[Plotly](https://img.shields.io/badge/Charts-Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[!\[Database](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)

**Python · Streamlit · NLP · Statistical Analysis · Machine Learning · Trend Forecasting**

</div>

\---

## Table of Contents

* [Project Overview](#project-overview)
* [Problem Statement](#problem-statement)
* [Project Goals](#project-goals)
* [Key Capabilities](#key-capabilities)
* [Dashboard Walkthrough](#dashboard-walkthrough)
* [Screenshots and Visual Showcase](#screenshots-and-visual-showcase)
* [System Architecture](#system-architecture)
* [End-to-End Data Flow](#end-to-end-data-flow)
* [Technology Stack](#technology-stack)
* [Repository Structure](#repository-structure)
* [Analytics and Methodology](#analytics-and-methodology)

  * [Content Data Normalisation](#1-content-data-normalisation)
  * [Virality Scoring](#2-virality-scoring)
  * [Comment Relatability and NLP](#3-comment-relatability-and-nlp)
  * [Statistical Experiment Analysis](#4-statistical-experiment-analysis)
  * [Machine-Learning Recommendations](#5-machine-learning-recommendations)
  * [Trend Detection and Forecasting](#6-trend-detection-and-forecasting)
* [Supported Data Sources](#supported-data-sources)
* [Dataset and Data Dictionary](#dataset-and-data-dictionary)
* [Generated Outputs](#generated-outputs)
* [Prerequisites](#prerequisites)
* [Installation and Execution](#installation-and-execution)

  * [Windows](#windows-cmd)
  * [macOS and Linux](#macos-and-linux)
* [Command-Line Reference](#command-line-reference)
* [Environment Configuration](#environment-configuration)
* [Using CSV Data](#using-csv-data)
* [Connecting Instagram](#connecting-instagram)
* [Connecting YouTube](#connecting-youtube)
* [Optional Integrations](#optional-integrations)
* [Testing and Validation](#testing-and-validation)
* [Reproducibility](#reproducibility)
* [Security and Privacy](#security-and-privacy)
* [Known Limitations](#known-limitations)
* [Troubleshooting](#troubleshooting)
* [Deployment Notes](#deployment-notes)
* [Potential Future Improvements](#potential-future-improvements)
* [Contributing](#contributing)
* [License](#license)
* [Acknowledgements and References](#acknowledgements-and-references)

\---

## Project Overview

The **Data-Driven Social Engagement Initiative** is an end-to-end social-content analytics project designed to turn post-level performance and audience-comment data into interpretable insights. It combines data ingestion, data cleaning, feature engineering, natural language processing, statistical testing, machine-learning-based content recommendations, time-series trend analysis, and an interactive Streamlit dashboard.

The platform helps an analyst investigate questions such as:

* Which content topics have the strongest weighted engagement?
* Do shares and saves contribute more to the project's virality score than likes?
* What proportion of available comments are classified as relatable by the rule-based NLP workflow?
* Are observed differences across formats, hooks, caption styles, or posting windows statistically distinguishable?
* Which content combinations does the recommendation model rank highly based on historical data?
* Which tracked topic keywords are increasing in interest, and what does a four-week forecast suggest?

The application supports four ingestion modes:

1. **Demo mode** — reproducible synthetic post, comment, and trend data; no API credentials required.
2. **CSV mode** — user-provided post and comment exports based on the included templates.
3. **Instagram mode** — data retrieved through the Instagram Graph API for an eligible account with configured credentials.
4. **YouTube mode** — public video and comment data retrieved through the YouTube Data API v3.

The default database is SQLite, so a local demonstration can run without setting up a separate database server.

> \\\\\\\*\\\\\\\*Important:\\\\\\\*\\\\\\\* Demo records are synthetic. Their results demonstrate the analytics workflow and must not be represented as findings from a real social-media account.

## Problem Statement

Content decisions are often made by looking at surface-level metrics in isolation. Likes alone do not describe whether viewers saved, shared, discussed, or connected with a post. Similarly, historical performance differences can be misleading when sample sizes are small or when multiple comparisons are made.

This project brings several analytical perspectives into one workflow: weighted engagement measurement, comment-level relatability signals, inferential statistics, model-driven content ranking, and topic-interest forecasting. The dashboard makes these outputs accessible without requiring the user to inspect each intermediate file manually.

## Project Goals

* Build a repeatable pipeline for generating, importing, normalising, and analysing social-content data.
* Give higher weights to high-intent engagement actions such as shares and saves in the custom Viral Coefficient.
* Extract comment-level relatability signals using linguistic triggers and polarity analysis.
* Compare content attributes using statistical tests, effect sizes, confidence intervals, and multiple-testing correction.
* Rank candidate content combinations using a Gradient Boosting regression model.
* Track topic-keyword interest and estimate a four-week trend trajectory.
* Present the results through a filterable, multi-section Streamlit dashboard.
* Generate reusable CSV outputs and a Markdown strategy report.

## Key Capabilities

|Area|Capability|Implementation|
|-|-|-|
|Data ingestion|Demo generation, CSV import, Instagram Graph API and YouTube Data API v3|`src/data\\\\\\\_generator.py`, `src/collector.py`|
|Data preparation|Schema normalisation, inferred topic/caption attributes, derived time features and duplicate removal|`src/utils.py`, `run\\\\\\\_pipeline.py`|
|Engagement analytics|Weighted Viral Coefficient, engagement rate, save-to-share ratio and topic ranking|`src/virality.py`|
|Audience analysis|Relatable/Neutral comment labels, polarity scores, trigger groups and post-level aggregation|`src/sentiment.py`|
|NLP evaluation|Rule-based evaluation and TF-IDF + Logistic Regression cross-validation baseline|`src/evaluate\\\\\\\_nlp.py`|
|Experimentation|Two-group and multi-group tests, effect sizes, bootstrap intervals, adjusted p-values and sample-size planning|`src/ab\\\\\\\_testing.py`|
|Recommendations|Gradient Boosting model, cross-validation, feature importance and a balanced weekly plan|`src/recommender.py`|
|Trend analytics|Topic momentum, Emerging/Rising/Stable/Declining status and four-week damped-Holt forecast|`src/trends.py`|
|Visualisation|Seven dashboard sections with interactive Plotly charts and filters|`app/dashboard.py`, `app/style.py`|
|Reporting|Downloadable CSV outputs and generated Markdown report|`src/report.py`, `run\\\\\\\_pipeline.py`|

## Dashboard Walkthrough

The Streamlit application contains seven sections. The sidebar filters the displayed post data by date range, topic, video format, and hook type.

|Dashboard section|What it presents|
|-|-|
|**Overview**|Summary KPIs, automatically generated observations, virality over time, topic leaderboard, time-slot/topic heatmap, and weighted engagement-action mix.|
|**Virality \& Growth**|Topic-level virality versus follower growth, post-level relationship analysis, save-to-share ratio over time, and top-performing post records.|
|**Sentiment (NLP)**|Relatable-comment share, relatability by topic, trigger-frequency distribution, high-scoring comments, common audience words, and an interactive single-comment classifier.|
|**Experiments**|Statistical verdicts, adjusted significance, effect-size comparisons, configurable group/metric exploration, full test results, and a sample-size planner.|
|**Strategy**|A ranked next-week content plan with predicted Viral Coefficient ranges, rationale, feature importance, and a CSV download.|
|**Trends**|Topic-keyword status, recent growth, current interest, four-week forecast values, and historical-versus-forecast charts.|
|**Data \& Model Quality**|Data quality checks, NLP evaluation metrics, confusion matrix, model error examples, and downloads for posts, comments, and the strategy report.|

## Screenshots and Visual Showcase

The source archive does **not** include captured screenshots of the running dashboard. Capture the real application after completing the [installation and execution](#installation-and-execution) steps, then save the images in the exact folder shown below.

### Screenshot folder location

Create or use this folder relative to the repository root:

```text
docs/
└── screenshots/
    ├── 01-overview.png
    ├── 02-virality-growth.png
    ├── 03-sentiment-nlp.png
    ├── 04-experiments.png
    ├── 05-strategy.png
    ├── 06-trends.png
    └── 07-data-model-quality.png
```

### \## 📸 Dashboard Gallery

### 

### Explore the key modules of the Social Engagement Analytics Platform through the following application screenshots.

### 

### \### 01 — Dashboard Overview

### 

### !\[Overview Dashboard](docs/screenshots/overview.png)

### 

### \### 02 — Virality and Growth Analytics

### 

### !\[Virality and Growth](docs/screenshots/virality-growth.png)

### 

### \### 03 — Sentiment Analysis and NLP

### 

### !\[Sentiment and NLP](docs/screenshots/sentiment-nlp.png)

### 

### \### 04 — Statistical Experiments and A/B Testing

### 

### !\[Statistical Experiments](docs/screenshots/experiments.png)

### 

### \### 05 — Content Strategy and Recommendations

### 

### !\[Content Strategy](docs/screenshots/strategy.png)

### 

### \### 06 — Trend Analysis and Forecasting

### 

### !\[Trend Analysis](docs/screenshots/trends.png)

### 

### \### 07 — Data and Model Quality

### 

!\[Data and Model Quality](docs/screenshots/data-quality.png)

---

### How to add screenshots

1. Run the dashboard locally using the commands in [Installation and Execution](#installation-and-execution).
2. Open the local Streamlit address printed in the terminal (normally `http://localhost:8501`).
3. Navigate to each dashboard section and set useful filters so that the charts and tables contain visible data.
4. Capture the application using Windows Snipping Tool (`Win + Shift + S`) or an equivalent screenshot utility.
5. Save each image using the exact filename above inside `docs/screenshots/`.
6. Review the images before publishing. Hide API keys, access tokens, private account identifiers, and identifiable user comments.
7. Stage and push the image files with Git. The relative Markdown image paths above will then resolve automatically on GitHub.

Recommended screenshot quality: capture the full dashboard content area at a readable desktop resolution, keep the browser zoom consistent, and avoid including unrelated windows or personal desktop information.

## System Architecture

The project follows a modular pipeline architecture. Data sources feed a single command-line orchestrator; the orchestrator calls independent analytics modules and persists the resulting tables for the dashboard and report generator.

```mermaid
flowchart TD
    A\\\\\\\[Data Sources] --> B{Selected Source}
    B --> C\\\\\\\[Demo Data Generator]
    B --> D\\\\\\\[CSV Import]
    B --> E\\\\\\\[Instagram Graph API]
    B --> F\\\\\\\[YouTube Data API v3]
    C --> G\\\\\\\[run\\\\\\\_pipeline.py]
    D --> G
    E --> G
    F --> G
    G --> H\\\\\\\[Schema Normalisation and Quality Checks]
    H --> I\\\\\\\[Comment NLP and Evaluation]
    H --> J\\\\\\\[Viral Coefficient and Topic Analysis]
    I --> K\\\\\\\[A/B Testing]
    J --> K
    K --> L\\\\\\\[Gradient Boosting Recommender]
    L --> M\\\\\\\[Trend Analysis and Forecasting]
    M --> N\\\\\\\[SQLite Database and CSV Outputs]
    N --> O\\\\\\\[Streamlit Dashboard]
    N --> P\\\\\\\[Markdown Strategy Report]
```

### Component responsibilities

|Component|Responsibility|
|-|-|
|`run\\\\\\\_pipeline.py`|Parses CLI arguments, selects a data source, runs the analytics sequence, writes database tables and CSV outputs, and creates the strategy report.|
|`src/collector.py`|Retrieves permitted platform data or loads user-provided CSV files.|
|`src/data\\\\\\\_generator.py`|Creates reproducible synthetic posts, comments, and trend histories.|
|`src/utils.py`|Normalises input records and derives topic, format, weekday, hour, and time-slot fields.|
|`src/sentiment.py`|Calculates polarity and relatability features for comments and aggregates comment signals to posts.|
|`src/virality.py`|Calculates the custom Viral Coefficient, ranks topics, and tests topic-level differences and growth association.|
|`src/ab\\\\\\\_testing.py`|Runs group comparisons, estimates effect sizes and bootstrap intervals, and applies false-discovery-rate correction.|
|`src/recommender.py`|Fits the Gradient Boosting model, scores candidate content combinations, and selects a balanced weekly plan.|
|`src/trends.py`|Analyses keyword momentum and creates four-week damped-Holt forecasts.|
|`src/db.py`|Writes and reads analytical tables through SQLite by default, with an optional SQLAlchemy database connection.|
|`src/report.py`|Produces the Markdown strategy report.|
|`app/dashboard.py`|Loads persisted tables and renders the seven-section Streamlit user interface.|

## End-to-End Data Flow

1. **Source selection:** the user selects `demo`, `csv`, `instagram`, or `youtube`.
2. **Ingestion:** the selected module returns post and comment DataFrames.
3. **Normalisation:** post columns are completed, numeric values are converted, missing retention values are imputed, and time-derived attributes are created.
4. **Quality checks:** duplicate post IDs are removed and basic data-quality indicators are calculated.
5. **Comment analysis:** comments are tagged and evaluated; comment-level signals are aggregated to the related posts.
6. **Virality analysis:** the Viral Coefficient, topic summaries, confidence intervals, and follower-growth correlation are calculated.
7. **Experiment analysis:** content attributes are compared across the selected performance metrics.
8. **Recommendation:** the Gradient Boosting model estimates candidate performance and builds a weekly plan.
9. **Trend analysis:** trend keywords are classified and forecast for four future weeks.
10. **Persistence and reporting:** outputs are stored as SQLite tables and CSV files, then a Markdown strategy report is generated.
11. **Visualisation:** the Streamlit dashboard reads the database tables and renders the interactive analysis.

## Technology Stack

|Category|Technologies|
|-|-|
|Language|Python|
|Application framework|Streamlit|
|Data manipulation|Pandas, NumPy|
|Statistical analysis|SciPy|
|Machine learning|scikit-learn, Gradient Boosting Regressor, Logistic Regression|
|Natural language processing|NLTK VADER (when available), TextBlob fallback, TF-IDF|
|Visualisation|Plotly Express, Plotly Graph Objects|
|Database|SQLite by default; optional SQLAlchemy-backed database URL|
|API integration|Requests, Instagram Graph API, YouTube Data API v3|
|Configuration|`python-dotenv`, `.env` file|
|Testing|pytest|
|Optional trend retrieval|`pytrends`|

## Repository Structure

```text
data-driven-social-engagement-initiative/
│
├── app/
│   ├── dashboard.py              # Seven-section Streamlit dashboard
│   └── style.py                  # Dashboard CSS, palette and Plotly styling
│
├── src/
│   ├── \\\\\\\_\\\\\\\_init\\\\\\\_\\\\\\\_.py
│   ├── collector.py              # Demo, CSV, Instagram and YouTube ingestion
│   ├── data\\\\\\\_generator.py         # Synthetic post, comment and trend data
│   ├── utils.py                  # Schema normalisation and feature derivation
│   ├── sentiment.py              # Comment polarity and relatability analysis
│   ├── evaluate\\\\\\\_nlp.py           # Rule-based and TF-IDF model evaluation
│   ├── virality.py               # Viral Coefficient and topic analysis
│   ├── ab\\\\\\\_testing.py             # Statistical experiment framework
│   ├── recommender.py             # Gradient Boosting content recommender
│   ├── trends.py                 # Topic trend analysis and forecasting
│   ├── db.py                     # SQLite / optional SQLAlchemy persistence
│   └── report.py                 # Markdown strategy report generation
│
├── data/
│   ├── templates/
│   │   ├── posts\\\\\\\_template.csv    # Input template for post-level data
│   │   └── comments\\\\\\\_template.csv # Input template for comment-level data
│   └── labeled\\\\\\\_comments.csv      # Hand-labelled NLP evaluation examples
│
├── docs/
│   └── screenshots/              # Add the seven dashboard screenshots here
│
├── content\\\\\\\_series/
│   └── content\\\\\\\_series.md         # 12-episode, four-week example content plan
│
├── reports/
│   └── .gitkeep                  # Generated strategy report is created at runtime
│
├── tests/
│   └── test\\\\\\\_core.py              # Core analytics and helper tests
│
├── .streamlit/
│   └── config.toml               # Dark theme and Streamlit client settings
│
├── .env.example                  # Blank environment-variable template
├── .gitignore                    # Excludes credentials, environments and generated data
├── config.py                     # Paths, random seed, alpha and analytical weights
├── requirements.txt              # Required Python packages
├── run\\\\\\\_pipeline.py               # Main pipeline entry point
├── start.bat                     # Windows setup and launch helper
└── start.sh                      # macOS/Linux setup and launch helper
```

Generated databases, derived data exports, and the strategy report are created when the pipeline runs. They are intentionally excluded from version control by `.gitignore`.

## Analytics and Methodology

### 1\. Content Data Normalisation

`src/utils.py` standardises post-level data before the analytical modules consume it.

It derives or normalises:

* A post identifier when one is not supplied.
* Topic labels from caption keywords when a topic is absent.
* Caption style as `Question`, `Listicle`, or `Story` when it is not supplied.
* Video format as `Short` for videos up to and including 45 seconds, otherwise `Long`.
* Hour, weekday, week-start, and posting-time slot (`Morning`, `Afternoon`, `Evening`, or `Night`).
* Numeric engagement columns and retention values.

Missing numeric engagement fields receive defaults in the normalisation function. Missing retention is filled using the median available retention value, or `0.5` when no usable values exist. Views are clipped to a minimum of one to avoid division by zero in downstream ratios.

### 2\. Virality Scoring

The project calculates a custom **Viral Coefficient (VC)**. Shares and saves receive larger weights than likes because the score is designed to prioritise higher-intent engagement actions.

The implementation uses:

\[
VC = 100 \\times \\frac{5S + 4V + 2C + 0.5L}{\\text{Views}} \\times (0.5 + R)
]

Where:

|Symbol|Meaning|Weight|
|-|-|-:|
|`S`|Shares|5.0|
|`V`|Saves|4.0|
|`C`|Comment count|2.0|
|`L`|Likes|0.5|
|`R`|Retention rate, represented as a fraction from 0 to 1|Multiplier|

The weights are configurable in `config.py` under `WEIGHTS`.

Additional calculated measures include:

* **Engagement rate:** `(likes + comments + shares + saves) / views × 100`.
* **Save-to-share ratio:** `saves / shares` (undefined when shares are zero).
* **Topic summary:** mean Viral Coefficient, bootstrap 95% interval, average shares/saves, save-to-share ratio, follower gains, and relatable-comment percentage.
* **Topic difference test:** Kruskal–Wallis test across topic groups with at least three observations.
* **Virality-growth association:** Spearman rank correlation between Viral Coefficient and followers gained.

> The Viral Coefficient is a project-defined analytical score. It is not an official metric published by Instagram, YouTube, or another platform, and its numeric scale should not be compared directly with an unrelated platform's proprietary score.

### 3\. Comment Relatability and NLP

`src/sentiment.py` analyses each comment using weighted linguistic trigger groups and a polarity score.

The trigger families are:

|Trigger family|Purpose|Weight|
|-|-|-:|
|Identification|Language indicating that the commenter recognises themselves in the content|1.0|
|Problem awareness|Language indicating recognition of a previously unspoken or shared problem|1.0|
|Need / save intent|Language indicating a desire to save or revisit the content|0.7|
|Share intent|Language indicating an intention to send or share the content|0.7|
|Emotion words|Selected emotion and experience-related terms|0.4|

The implementation adds the weights of the trigger families that appear in a comment, scales the total to a score between 0 and 1, and applies a threshold of `0.6`:

* `Relatable` — score is at least `0.6`.
* `Neutral` — score is below `0.6` or a configured negation phrase is detected.

For polarity, the code attempts to use NLTK VADER first, then TextBlob, then a small built-in positive/negative word lexicon if those engines are unavailable. The selected polarity value is stored alongside the relatability score and trigger hits.

`src/evaluate\\\\\\\_nlp.py` compares two approaches using `data/labeled\\\\\\\_comments.csv`:

1. The rule-based trigger method, evaluated against the full labelled file. The trigger list was tuned while reviewing this labelled set, so its reported performance may be optimistic.
2. A TF-IDF vectorizer with unigram/bigram features and Logistic Regression, evaluated using stratified five-fold cross-validation.

The dashboard exposes accuracy, precision, recall, F1, confusion-matrix information, and rule-based error examples. These results should be interpreted in light of the small labelled evaluation set.

### 4\. Statistical Experiment Analysis

`src/ab\\\\\\\_testing.py` compares performance across four content attributes:

* Format: Short vs Long.
* Hook: Visual vs Text.
* Caption style.
* Posting time slot.

The analysed metrics are Viral Coefficient, retention rate, followers gained, and relatable-comment percentage, when available.

|Group configuration|Primary test|Additional analysis|
|-|-|-|
|Two groups|Mann–Whitney U|Welch independent-samples t-test, Cohen's d, bootstrap 95% interval of the mean difference|
|Three or more groups|Kruskal–Wallis|One-way ANOVA and epsilon-squared effect-size estimate|

The framework then applies the **Benjamini–Hochberg false-discovery-rate correction** across the primary p-values. The configured significance threshold is `ALPHA = 0.05` in `config.py`.

A sample-size helper estimates the approximate number of posts per group for a target Cohen's d, two-sided alpha, and statistical power.

**Interpretation warning:** These comparisons use historical content records. Unless the content variants were assigned through a properly randomised experiment, observed differences are associations and do not prove that a format, hook, caption style, or posting time caused the outcome.

### 5\. Machine-Learning Recommendations

`src/recommender.py` builds a `GradientBoostingRegressor` to estimate log-transformed Viral Coefficient from:

* Topic.
* Hook type.
* Caption style.
* Posting-time slot.
* Video length in seconds.

Categorical variables are one-hot encoded. The model uses cross-validated predictions to estimate residual spread and reports a cross-validated R² value. It then scores a candidate grid of topic, hook, caption-style, time-slot, and video-length combinations.

The recommendation process:

1. Builds candidate combinations from values present in the historical post data and the configured time slots and video-length choices.
2. Predicts expected Viral Coefficient for each candidate.
3. Derives an approximate P10–P90 range from the cross-validated residual spread.
4. Applies a bounded topic-momentum adjustment from the trend module.
5. Selects a weekly plan while attempting to balance Short and Long formats and avoid repeating topics unnecessarily.
6. Adds a rationale, historical topic average, estimated uplift, and priority order.

The output is a decision-support ranking, not a guarantee of future performance. Model quality depends on the amount, representativeness, and consistency of the input data. The reported P10–P90 range is a residual-based approximation rather than a formally calibrated prediction interval.

### 6\. Trend Detection and Forecasting

`src/trends.py` processes weekly interest values for configured keywords and maps each keyword to a project topic.

It calculates:

* Recent four-week average interest.
* Previous four-week average interest.
* Percentage growth between the two windows.
* A recent linear slope.
* A four-week forecast from a damped Holt level-and-trend method.

The status rules in the implementation are:

|Status|Rule|
|-|-|
|`Emerging (act now)`|Recent growth is above 15%, slope is positive, and the recent average remains below the mainstream threshold of 60.|
|`Rising (mainstream)`|Recent growth is above 15% and slope is positive, but the topic does not satisfy the emerging condition.|
|`Declining`|Recent growth is below -10%.|
|`Stable`|None of the above conditions apply.|

The four-week forecast is clipped to the 0–100 interest scale. Demo mode uses simulated trend histories. The optional live mode uses `pytrends`, an unofficial integration that may be rate-limited or unavailable.

## Supported Data Sources

|Source|Invocation|Credentials|Notes|
|-|-|-|-|
|Synthetic demo|`--source demo` (default)|Not required|Generates synthetic posts, comments, and trend data.|
|CSV files|`--source csv`|Not required|Uses the included column templates; comments are optional.|
|Instagram|`--source instagram`|Instagram Graph API access token and user ID|Intended for an eligible Business/Creator account with the required permissions.|
|YouTube|`--source youtube`|YouTube Data API key and channel ID|Retrieves public video statistics and accessible top-level comments. Some metrics used by the custom score are not exposed by the public API.|
|Google Trends|`--live-trends`|No API key in this project|Optional `pytrends` integration; unofficial and subject to availability/rate limits.|

The collector uses official platform APIs rather than browser scraping. The Instagram Graph API base URL is currently defined as Graph API **v19.0** in `src/collector.py`; verify the supported API version and required permissions against Meta's current documentation before live use.

## Dataset and Data Dictionary

### Included reference data

* `data/labeled\\\\\\\_comments.csv` contains 89 labelled examples used by the NLP evaluation routine.
* `data/templates/posts\\\\\\\_template.csv` provides a reference schema and sample rows for post-level CSV input.
* `data/templates/comments\\\\\\\_template.csv` provides a reference schema and sample rows for comment-level CSV input.
* Demo mode generates 120 posts by default and creates associated comments and a 26-week simulated trend history. The number of generated posts can be changed through `--n-posts`.

The generator deliberately embeds differences across topics, formats, hooks, and posting times so that the analysis modules have patterns to discover. This is useful for demonstrating the workflow, but it also means demo findings are not independent real-world evidence.

### Post-level input fields

The reference file is `data/templates/posts\\\\\\\_template.csv`.

|Column|Description|Guidance|
|-|-|-|
|`post\\\\\\\_id`|Unique post identifier|Strongly recommended, especially when importing comments.|
|`platform`|Platform/source label|Example: `instagram` or `youtube`.|
|`caption`|Caption or text associated with the content|Used for topic/caption inference when labels are not supplied.|
|`topic`|Topic classification|Optional; inferred from configured keywords when absent.|
|`hook`|Hook type|Example: `Visual` or `Text`; defaults to `Unknown` when absent.|
|`caption\\\\\\\_style`|Caption style|Example: `Question`, `Story`, or `Listicle`; inferred when absent.|
|`video\\\\\\\_length\\\\\\\_sec`|Video duration in seconds|Numeric; defaults to 30 when absent.|
|`posted\\\\\\\_at`|Publication timestamp|Required for time-based features; use a parseable date/time.|
|`views`|Views or reach proxy|Numeric; defaults to zero and is clipped to at least one during normalisation.|
|`likes`|Likes|Numeric; defaults to zero.|
|`comments\\\\\\\_count`|Comment count reported for the post|Numeric; defaults to zero.|
|`shares`|Shares|Numeric; defaults to zero.|
|`saves`|Saves|Numeric; defaults to zero.|
|`retention\\\\\\\_rate`|Retention value|Use a fraction from 0 to 1 (for example, `0.64` for 64%); missing values are imputed.|
|`followers\\\\\\\_gained`|Follower count attributed to the post|Numeric; defaults to zero.|

### Comment-level input fields

The reference file is `data/templates/comments\\\\\\\_template.csv`.

|Column|Description|Guidance|
|-|-|-|
|`comment\\\\\\\_id`|Unique comment identifier|Recommended for traceability.|
|`post\\\\\\\_id`|Parent post identifier|Must match the related post ID to aggregate comment features to posts.|
|`text`|Comment text|Required for NLP tagging.|
|`like\\\\\\\_count`|Likes received by the comment|Numeric; used in dashboard sorting.|
|`commented\\\\\\\_at`|Comment timestamp|Recommended for auditability and future time-based analysis.|

### Input preparation guidance

* Keep one post per row and one comment per row.
* Keep IDs stable and consistent across the post and comment files.
* Use parseable timestamps (for example, `2026-09-01 20:00`).
* Store numeric counts as numbers, not strings with commas or units.
* Store retention as a fraction between 0 and 1, not as a percentage between 0 and 100.
* Do not include private messages, personal identifiers, or data you do not have permission to process.

## Generated Outputs

Running `python run\\\\\\\_pipeline.py` creates or replaces the following local outputs:

|Output|Purpose|
|-|-|
|`data/engagement.db`|SQLite database containing the analysis tables.|
|`data/posts.csv`|Normalised and enriched post records.|
|`data/comments.csv`|Tagged comment records.|
|`data/topic\\\\\\\_summary.csv`|Topic-level virality summaries and confidence intervals.|
|`data/ab\\\\\\\_results.csv`|Statistical experiment comparisons and adjusted p-values.|
|`data/recommendations.csv`|Ranked weekly content recommendations.|
|`data/trends.csv`|Trend-interest history.|
|`data/trend\\\\\\\_analysis.csv`|Keyword growth, slope, status, and four-week forecast summary.|
|`data/trend\\\\\\\_forecast.csv`|Four-week forecast rows by keyword.|
|`data/feature\\\\\\\_importance.csv`|Top recommender feature importances.|
|`data/data\\\\\\\_quality.csv`|Basic ingestion and data-quality checks.|
|`data/nlp\\\\\\\_metrics.csv`|NLP model evaluation metrics.|
|`data/nlp\\\\\\\_confusion.csv`|Rule-based NLP confusion-matrix values.|
|`data/nlp\\\\\\\_errors.csv`|Labelled examples misclassified by the rule-based method.|
|`data/structured\\\\\\\_dataset\\\\\\\_posts.csv`|Enriched post-level analysis dataset.|
|`data/structured\\\\\\\_dataset\\\\\\\_comments.csv`|Enriched comment-level analysis dataset.|
|`reports/strategy\\\\\\\_report.md`|Generated Markdown summary of findings and recommendations.|

Generated files may contain sensitive information when real data is used. They are excluded from Git by default. Keep them local unless you have reviewed and explicitly approved the data for publication.

## Prerequisites

* Python **3.10 or newer** is recommended for recreating the supplied development environment; the project archive's included virtual environment was built with CPython 3.10.
* Git, if you plan to clone or version the project.
* An internet connection for installing packages and, when applicable, downloading the NLTK VADER lexicon or calling external APIs.
* No separate database server is needed for the default SQLite setup.

The repository does not currently declare a formal Python support matrix. If you encounter package compatibility issues on a newer interpreter, try Python 3.10 in a fresh virtual environment.

## Installation and Execution

### Windows (CMD)

Open Command Prompt in the extracted repository root. The root is the folder that contains `run\\\\\\\_pipeline.py`, `requirements.txt`, and `config.py`.

```cmd
cd /d "C:\\\\\\\\Projects\\\\\\\\data-driven-social-engagement-initiative"
```

Create and activate an isolated environment:

```cmd
py -3.10 -m venv .venv
.venv\\\\\\\\Scripts\\\\\\\\activate
```

Upgrade pip and install the dependencies:

```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the complete demo pipeline:

```cmd
python run\\\\\\\_pipeline.py
```

Start the dashboard:

```cmd
python -m streamlit run app/dashboard.py
```

Streamlit prints a local address in the terminal. Open the displayed address; the default is normally:

```text
http://localhost:8501
```

Keep the terminal running while using the dashboard. To stop the local server, press `Ctrl + C` in the terminal.

### macOS and Linux

From the repository root:

```bash
cd /path/to/data-driven-social-engagement-initiative
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run\\\\\\\_pipeline.py
python -m streamlit run app/dashboard.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Optional launcher scripts

The repository also includes convenience launchers:

* Windows: `start.bat`
* macOS/Linux: `bash start.sh`

These scripts create a `venv/` environment if it is missing, install `requirements.txt`, run the default demo pipeline, and launch the dashboard. They use a folder named `venv`, whereas the manual steps above use `.venv`; both are local environments and are excluded from Git.

### First-run workflow

The recommended order is:

1. Create and activate a virtual environment.
2. Install dependencies.
3. Run `python run\\\\\\\_pipeline.py` to generate the SQLite tables and local CSV outputs.
4. Run `python -m streamlit run app/dashboard.py`.
5. Open the local dashboard and inspect each of the seven sections.
6. Capture screenshots and add them to `docs/screenshots/`.
7. Run the test suite with `python -m pytest -q`.

The dashboard reads its analytical tables from the configured database. If the `posts` table does not exist, it displays a message asking you to run the pipeline first.

## Command-Line Reference

`run\\\\\\\_pipeline.py` exposes the following arguments:

|Argument|Default|Description|
|-|-|-|
|`--source`|`demo`|Data source: `demo`, `instagram`, `youtube`, or `csv`.|
|`--n-posts`|`120`|Number of posts to generate in demo mode.|
|`--posts`|None|Path to the posts CSV when `--source csv` is selected.|
|`--comments`|None|Optional path to the comments CSV when `--source csv` is selected.|
|`--live-trends`|Off|Attempt to retrieve live trend interest through the optional `pytrends` package.|

Examples:

```bash
# Default synthetic demonstration
python run\\\\\\\_pipeline.py

# Generate a larger synthetic demonstration
python run\\\\\\\_pipeline.py --source demo --n-posts 250

# Import post and comment CSV files
python run\\\\\\\_pipeline.py --source csv --posts data/my\\\\\\\_posts.csv --comments data/my\\\\\\\_comments.csv

# Import posts only (comments are optional)
python run\\\\\\\_pipeline.py --source csv --posts data/my\\\\\\\_posts.csv

# Use the configured Instagram account
python run\\\\\\\_pipeline.py --source instagram

# Use the configured YouTube channel
python run\\\\\\\_pipeline.py --source youtube

# Attempt live Google Trends collection
python run\\\\\\\_pipeline.py --live-trends
```

The `--live-trends` option can be combined with a selected data source. If live trend retrieval fails, the pipeline catches the exception and continues with simulated trend data.

## Environment Configuration

The repository includes `.env.example` as a template. Create a local `.env` file in the repository root only when you need credentials or a non-default database connection.

Windows CMD:

```cmd
copy .env.example .env
notepad .env
```

macOS/Linux:

```bash
cp .env.example .env
nano .env
```

|Variable|Required for|Description|
|-|-|-|
|`DB\\\\\\\_URL`|Optional database override|Defaults to a SQLite database at `data/engagement.db`.|
|`IG\\\\\\\_ACCESS\\\\\\\_TOKEN`|Instagram source|Access token for an eligible Instagram Graph API integration.|
|`IG\\\\\\\_USER\\\\\\\_ID`|Instagram source|Instagram user/account ID used by the collector.|
|`YOUTUBE\\\\\\\_API\\\\\\\_KEY`|YouTube source|API key for YouTube Data API v3.|
|`YOUTUBE\\\\\\\_CHANNEL\\\\\\\_ID`|YouTube source|Channel ID whose uploads are collected.|

Demo and CSV modes do not require platform API credentials. Do not commit `.env`; only the blank `.env.example` belongs in the repository.

## Using CSV Data

CSV mode is the simplest way to analyse exports from a social platform without configuring API access.

1. Copy `data/templates/posts\\\\\\\_template.csv` and populate it with post-level records.
2. Copy `data/templates/comments\\\\\\\_template.csv` and populate it with comments, if available.
3. Ensure that `post\\\\\\\_id` in the comments file matches `post\\\\\\\_id` in the posts file.
4. Run the pipeline with `--source csv` and provide the file paths.

Example:

```bash
python run\\\\\\\_pipeline.py \\\\\\\\
  --source csv \\\\\\\\
  --posts data/my\\\\\\\_posts.csv \\\\\\\\
  --comments data/my\\\\\\\_comments.csv
```

The comments file is optional. When it is omitted, the pipeline creates an empty comment frame with the expected columns. The posts file must include a parseable `posted\\\\\\\_at` column. `src/utils.py` supplies defaults for several other fields and derives selected features when labels are absent.

## Connecting Instagram

The Instagram collector is written for an account that is eligible to use the Instagram Graph API and has the permissions required by Meta.

1. Configure the relevant Meta developer application and account access.
2. Obtain an access token and the appropriate Instagram user ID.
3. Put the values in the local `.env` file:

```dotenv
IG\\\\\\\_ACCESS\\\\\\\_TOKEN=your\\\\\\\_token\\\\\\\_here
IG\\\\\\\_USER\\\\\\\_ID=your\\\\\\\_instagram\\\\\\\_user\\\\\\\_id
```

4. Run:

```bash
python run\\\\\\\_pipeline.py --source instagram
```

The source code requests recent media, media insights, and available comments. API access, available insights, account eligibility, token expiry, and permissions are controlled by Meta. The implementation currently uses a Graph API v19.0 base URL and should be checked against the supported version and current platform requirements before production use.

## Connecting YouTube

The YouTube collector uses the YouTube Data API v3.

1. Create/configure a Google Cloud project and enable YouTube Data API v3.
2. Create an API key and identify the target channel ID.
3. Add the values to `.env`:

```dotenv
YOUTUBE\\\\\\\_API\\\\\\\_KEY=your\\\\\\\_api\\\\\\\_key\\\\\\\_here
YOUTUBE\\\\\\\_CHANNEL\\\\\\\_ID=your\\\\\\\_channel\\\\\\\_id\\\\\\\_here
```

4. Run:

```bash
python run\\\\\\\_pipeline.py --source youtube
```

The current collector retrieves public video metadata/statistics and accessible top-level comments for a limited batch of videos. The public API does not expose all fields used by the custom virality score (notably shares, saves, and retention in this workflow). Those fields should be supplied from an authorised analytics export when available. Missing values are normalised by the project and can affect the resulting score.

## Optional Integrations

### Live Google Trends data

The `pytrends` package is intentionally optional and is not installed by the base requirements file.

```bash
python -m pip install pytrends
python run\\\\\\\_pipeline.py --live-trends
```

The integration is unofficial and can be rate-limited or break if Google Trends changes its interface. The pipeline falls back to simulated trends if the live request fails.

### PostgreSQL database

The default SQLite mode needs no additional package. PostgreSQL support requires the optional dependencies commented in `requirements.txt`:

```bash
python -m pip install sqlalchemy psycopg2-binary
```

Then set `DB\\\\\\\_URL` in `.env` using a SQLAlchemy-compatible PostgreSQL URL, for example:

```dotenv
DB\\\\\\\_URL=postgresql+psycopg2://username:password@host:5432/database\\\\\\\_name
```

Use a managed secret store for hosted deployments. Do not commit database connection strings or passwords.

## Testing and Validation

The test suite is located in `tests/test\\\\\\\_core.py` and can be run from the repository root:

```bash
python -m pytest -q
```

The included test functions cover:

|Test|Validation focus|
|-|-|
|`test\\\\\\\_sentiment\\\\\\\_labels`|Expected labels for selected relatable, neutral, negated, and empty examples.|
|`test\\\\\\\_viral\\\\\\\_coefficient\\\\\\\_weights\\\\\\\_shares\\\\\\\_over\\\\\\\_likes`|Confirms that the configured weights make shares contribute more than likes in the test case.|
|`test\\\\\\\_benjamini\\\\\\\_hochberg\\\\\\\_monotone\\\\\\\_and\\\\\\\_bounded`|Checks adjusted p-values are bounded and monotonic in sorted order.|
|`test\\\\\\\_sample\\\\\\\_size\\\\\\\_calculator`|Checks expected sample-size behaviour across effect sizes.|
|`test\\\\\\\_ab\\\\\\\_detects\\\\\\\_planted\\\\\\\_effects`|Checks that the generated demo data contains a known format effect.|
|`test\\\\\\\_topic\\\\\\\_ranking\\\\\\\_matches\\\\\\\_planted\\\\\\\_truth`|Checks topic ranking against patterns planted in demo generation.|
|`test\\\\\\\_holt\\\\\\\_forecast\\\\\\\_continues\\\\\\\_trend`|Checks that the forecast continues an increasing synthetic series within bounds.|
|`test\\\\\\\_recommender\\\\\\\_plan\\\\\\\_is\\\\\\\_balanced`|Checks recommendation count, topic uniqueness, format coverage, and range ordering.|
|`test\\\\\\\_helpers`|Checks time-slot and topic-classification helpers.|

These tests are useful regression checks for the current implementation. A successful local test run should be recorded only after you execute the command in your own environment; this README does not claim that the tests have been run in every environment.

## Reproducibility

* The project uses `SEED = 42` in `config.py` for its synthetic data generator and several resampling/model operations.
* The default demo creates 120 posts unless another `--n-posts` value is supplied.
* Trend demo data uses 26 weeks by default.
* The synthetic generator anchors its timestamps relative to the current date. As a result, the random patterns are seed-controlled, but exact calendar dates shift when the generator is run on a different day.
* The pipeline overwrites its generated database tables and CSV outputs on each run. Back up outputs before re-running if you need to preserve a prior analysis.

## Security and Privacy

Before making the repository public:

* Keep `.env`, access tokens, API keys, passwords, and database credentials out of Git.
* Keep `.streamlit/secrets.toml` out of Git if it is introduced later.
* Do not commit a local SQLite database unless you have deliberately inspected and approved its contents.
* Do not publish private social-media exports, direct messages, account identifiers, or identifiable comments.
* Use `data/private/` or `data/local/` for local data; those paths are ignored by Git.
* Review screenshots for visible tokens, account IDs, usernames, and personal information.
* Confirm that you have permission to collect, process, store, and publish data from the relevant platform and account.
* Re-check `git status` before every public push.

The included `.gitignore` excludes local virtual environments, `.env` files, SQLite files, generated output tables, and generated reports. It is a safety aid, not a substitute for reviewing staged files.

## Known Limitations

1. **Synthetic demonstration data:** patterns are deliberately embedded in generated data to make the pipeline demonstrable. Demo findings do not establish real audience behaviour.
2. **Relatability is a heuristic label:** linguistic triggers and polarity are proxies; they do not understand every context, sarcasm, dialect, language, or cultural nuance.
3. **Small NLP evaluation set:** the labelled file contains 89 examples. It is not sufficient to establish broad generalisation across platforms, languages, or audiences.
4. **Rule-based evaluation optimism:** the trigger list was tuned while reviewing the labelled examples, so its evaluation on the same set may be optimistic.
5. **Historical comparisons are observational:** statistical significance in historical records is not proof of causation.
6. **Recommendation model depends on historical coverage:** sparse or biased combinations can lead to unstable recommendations and model estimates.
7. **Approximate recommendation ranges:** the P10–P90 values are built from cross-validated residual spread and are not formally calibrated uncertainty intervals.
8. **Platform metric availability:** Instagram permissions and YouTube public API fields differ. Some inputs to the custom Viral Coefficient may be unavailable from a given API.
9. **Trend integration is optional and unofficial:** live Google Trends retrieval through `pytrends` can fail or be rate-limited.
10. **No automated deployment workflow is included:** the repository provides a local Streamlit app and pipeline, not a configured cloud deployment, container, or CI/CD release pipeline.

## Troubleshooting

|Symptom|Likely cause|Suggested action|
|-|-|-|
|`ModuleNotFoundError` for a project package|Command was run outside the repository root or the environment is not activated|`cd` to the folder containing `run\\\\\\\_pipeline.py`, activate the virtual environment, and retry.|
|`streamlit` command is not recognised|Dependencies are not installed in the active environment|Run `python -m pip install -r requirements.txt`; launch with `python -m streamlit run app/dashboard.py`.|
|Dashboard says there is no data|Pipeline has not created the database tables, or `DB\\\\\\\_URL` points elsewhere|Run `python run\\\\\\\_pipeline.py` and confirm the configured database path.|
|Instagram raises a missing-credentials error|`IG\\\\\\\_ACCESS\\\\\\\_TOKEN` or `IG\\\\\\\_USER\\\\\\\_ID` is missing|Copy `.env.example` to `.env`, fill both values, and verify account permissions.|
|YouTube raises a missing-credentials error|API key or channel ID is missing|Configure `YOUTUBE\\\\\\\_API\\\\\\\_KEY` and `YOUTUBE\\\\\\\_CHANNEL\\\\\\\_ID` in `.env`.|
|Live trend request fails|Optional dependency missing, rate limit, or external service change|Install `pytrends`; if the request still fails, use the simulated trend data fallback.|
|VADER lexicon cannot be found|NLTK data is not available locally and automatic download failed|Check network access and install/download the NLTK `vader\\\\\\\_lexicon`; TextBlob or the built-in fallback may be used when VADER is unavailable.|
|Some engagement metrics are zero|The selected API does not expose those metrics or the source export omitted them|Add the available values through the CSV templates and interpret the custom score accordingly.|
|CSV import fails on dates or columns|`posted\\\\\\\_at` is missing/unparseable or the CSV structure differs from the template|Compare the file with `data/templates/posts\\\\\\\_template.csv` and `comments\\\\\\\_template.csv`.|

## Deployment Notes

The repository currently provides a local Streamlit application and a separate pipeline command. The database must contain the required analysis tables before the dashboard can render the full experience.

For a hosted deployment, plan for the following items before publishing:

1. Choose a host that supports the required Python dependencies and Streamlit process.
2. Decide how the data pipeline runs in the hosted environment and when the database is refreshed.
3. Provision a persistent database or regenerate the SQLite database as part of the deployment workflow.
4. Store platform credentials and database URLs in the hosting provider's secret manager, never in the repository.
5. Confirm platform API permissions, data retention obligations, and privacy requirements.
6. Capture and verify the production dashboard screenshots after deployment.

No Dockerfile, cloud-specific configuration, scheduled refresh worker, or CI/CD workflow is included in the current source tree. A deployment should not be described as production-ready until those operational requirements have been addressed.

## Potential Future Improvements

The following are possible extensions, not claims about functionality already implemented:

* Add a dedicated data validation layer with explicit schema contracts and richer error messages.
* Add multilingual sentiment/relatability models and a larger independently labelled evaluation set.
* Add model calibration and time-based holdout validation for recommendation estimates.
* Add experiment assignment, experiment tracking, and randomisation support for causal A/B tests.
* Add paginated API ingestion, token refresh handling, retries, and structured API error reporting.
* Add automated tests for API adapters, database persistence, and dashboard loading.
* Add CI checks for linting, type checking, unit tests, and dependency vulnerability scanning.
* Add an authenticated deployment mode and a scheduled data-refresh process.
* Add a versioned data dictionary and model/analysis run metadata for auditability.

## Contributing

Contributions should preserve the modular separation between ingestion, transformation, analytics, persistence, reporting, and presentation.

A suggested workflow:

1. Fork the repository and create a focused feature branch.
2. Keep credentials and private datasets out of commits.
3. Add or update tests for changed analytical behaviour.
4. Run `python -m pytest -q` from the repository root.
5. Run the demo pipeline and verify the dashboard when changing pipeline or UI behaviour.
6. Update this README when commands, configuration, data fields, or dashboard sections change.
7. Open a pull request describing the change, test evidence, and any migration or configuration impact.

## License

No `LICENSE` file is included in the supplied project. Until a license is selected and added by the project owner, do not assume that the code is licensed for unrestricted reuse, redistribution, or commercial use. Add a license only after confirming that you have the rights to license all included project material and dependencies/data artifacts.

## Acknowledgements and References

This project uses and integrates the following libraries and platform interfaces:

* [Python](https://www.python.org/) — application language.
* [Pandas](https://pandas.pydata.org/docs/) and [NumPy](https://numpy.org/doc/) — data manipulation and numerical operations.
* [SciPy](https://docs.scipy.org/doc/scipy/) — statistical tests and statistical distributions.
* [scikit-learn](https://scikit-learn.org/stable/) — TF-IDF, Logistic Regression, Gradient Boosting, and model evaluation.
* [Streamlit](https://docs.streamlit.io/) — interactive application framework.
* [Plotly](https://plotly.com/python/) — interactive data visualisation.
* [NLTK](https://www.nltk.org/) and [TextBlob](https://textblob.readthedocs.io/) — polarity analysis support.
* [Instagram Graph API](https://developers.facebook.com/docs/instagram-platform/) — eligible Instagram account data access.
* [YouTube Data API v3](https://developers.google.com/youtube/v3) — public video/channel data access.
* [SQLite](https://www.sqlite.org/docs.html) — default local persistence layer.

\---

<div align="center">

**The Data-Driven Social Engagement Initiative**  
*Measure engagement. Understand audience signals. Make better-informed content decisions.*

</div>

