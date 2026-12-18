# ✈️ Airline Tweet Sentiment Analyzer

An end-to-end NLP project that classifies US airline tweets as **negative**, **neutral** or **positive**. It compares a rule-based heuristic, VADER and several classical machine-learning pipelines, then deploys the best model as an interactive **Streamlit** web app.

> **Live app:** `<paste your Streamlit URL here>`

*Practical PR 1 — Red & White Skill Education.*

---

## Highlights

- Full workflow: data exploration → text cleaning → feature engineering → model comparison → error analysis → deployment.
- **8 approaches compared** on the same stratified hold-out set, from rules and VADER to TF-IDF n-grams and Word2Vec.
- Best model: **TF-IDF (1–2 grams) + Logistic Regression** — **79.2% accuracy, 0.738 macro-F1**, versus 0.56 for the best non-ML baseline.
- Model selected with **5-fold stratified cross-validation on training data only** (CV macro-F1 0.742 ± 0.010), so the test set stays untouched.
- Streamlit app with three selectable approaches, class probabilities, cleaned-text preview, POS tags and input validation.

## Dataset

[Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (Kaggle / CrowdFlower). It is not included in this repo; download `Tweets.csv` and place it in the project root.

| Property | Value |
|---|---|
| Raw tweets | 14,640 (15 columns) |
| After removing duplicate rows | 14,604 |
| Airlines | 6 (American, Delta, Southwest, US Airways, United, Virgin America) |
| Classes | negative 62.7% · neutral 21.2% · positive 16.1% |
| Train / test split | 11,683 / 2,921 (80/20, stratified, `random_state=42`) |

The data is strongly imbalanced toward negative tweets, so models use `class_weight='balanced'` and are ranked by **macro-F1** rather than accuracy alone.

![Class distribution, sentiment by airline and tweet length](screenshots/eda.jpg)

## Methodology

### 1. Text cleaning
A shared `clean_text` function: decodes HTML entities, lowercases, removes URLs and @mentions, keeps hashtag words, expands contractions (`can't` → `can not`, `n't` → ` not`), and strips digits and punctuation. Negation words (`no`, `not`, `nor`, `never`) are deliberately **kept** when removing stopwords, since `not happy` and `happy` mean opposite things. Cleaning reduced the vocabulary from 30,105 to 11,030 tokens.

### 2. Approaches compared

| Family | Approach |
|---|---|
| Rule-based | Hand-built positive/negative word lists with negation handling |
| Lexicon-based | NLTK VADER (compound score, ±0.05 thresholds) |
| Bag of Words | `CountVectorizer` + Multinomial Naive Bayes / Logistic Regression |
| TF-IDF | `TfidfVectorizer` + Logistic Regression |
| N-grams | TF-IDF with unigrams + bigrams, `min_df=2` + Logistic Regression |
| Embeddings | Word2Vec (Skip-gram, 100-d) averaged per tweet + Logistic Regression |
| Linguistic filter | POS-filtered text (adjectives, adverbs, verbs, negations) + N-gram model |

The notebook also verifies hand-computed Bag-of-Words and TF-IDF matrices against scikit-learn, and studies how n-gram range and `max_features` affect vocabulary size and memory.

## Results

Evaluated on the held-out test set (2,921 tweets).

| Features | Classifier | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Heuristic | rules | 0.549 | 0.561 |
| API-based | VADER | 0.537 | 0.508 |
| BoW | MultinomialNB | 0.774 | 0.676 |
| BoW | Logistic Regression | 0.779 | 0.732 |
| TF-IDF | Logistic Regression | 0.771 | 0.723 |
| **N-gram (1–2)** | **Logistic Regression** | **0.792** | **0.738** |
| Word2Vec (Skip-gram) | Logistic Regression | 0.715 | 0.657 |
| POS-filtered N-gram | Logistic Regression | 0.713 | 0.651 |

**Per-class performance of the selected model**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.88 | 0.86 | 0.87 | 1,832 |
| neutral | 0.60 | 0.67 | 0.63 | 618 |
| positive | 0.72 | 0.70 | 0.71 | 471 |

![Confusion matrix for the selected model](screenshots/confusion-matrix.jpg)

### Key findings

- **Learned features beat hand-written rules by a wide margin** (~0.74 vs ~0.56 macro-F1). Both baselines have high negative precision (~0.9) but low negative recall (< 0.5).
- **Bigrams help.** Phrases such as `on hold`, `can not`, `customer service` and `thank you` carry signal that single words miss.
- **Neutral is the hardest class.** The largest confusions are negative → neutral (196) and neutral → negative (145).
- **Averaged Word2Vec underperformed TF-IDF.** Averaging vectors on a ~12k-tweet corpus loses word-order and negation information.
- **POS filtering hurt** (−0.087 macro-F1), showing that nouns and other discarded words carry useful sentiment context.
- **Known weak spots:** sarcasm, slang/misspellings, emoji (removed by cleaning) and noisy labels.

## Project Structure

```
.
├── app.py                   # Streamlit application
├── nlp_utils.py             # clean_text() and heuristic_sentiment() shared by notebook and app
├── Project-1.ipynb          # Full analysis and model-training notebook
├── sentiment_model.joblib   # Trained TF-IDF (1–2 gram) + Logistic Regression pipeline
├── requirements.txt         # Pinned dependencies for the app
├── screenshots/             # Figures used in this README
└── Tweets.csv               # Dataset (download separately, not tracked)
```
## 📸 Preview
![Image](Image.png)
![Img](Img.png)
![Photo](Photo.png)


## Getting Started

**Prerequisites:** Python 3.9+ (the model was trained with scikit-learn 1.6.1; keep this version to load the saved pipeline safely).

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd <your-repo-folder>

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

NLTK resources (VADER lexicon, tokenizer and POS-tagger data) are downloaded automatically on first run.

### Re-running the notebook
The notebook needs a few extra packages beyond the app's requirements:

```bash
pip install jupyter matplotlib seaborn gensim
jupyter notebook Project-1.ipynb
```

Place `Tweets.csv` in the same folder as the notebook. Running the final cells regenerates `sentiment_model.joblib`.

## Using the App

1. Type a tweet, or click one of the three example buttons.
2. Choose an approach: **Heuristic**, **VADER** or **ML model** (default).
3. Click **Predict** to see the cleaned text, the sentiment label and — for the ML model — a class-probability chart. An expander shows POS tags.

**Input handling:** empty input triggers a warning, text over 500 characters is truncated, and tweets that are empty after cleaning (e.g. only a URL or emoji) return no prediction instead of a misleading label.

## Limitations & Future Work

- Emoji are discarded during cleaning even though they often carry strong sentiment; mapping them to text tokens is a natural next step.
- Sarcasm and negation beyond a short window remain difficult for bag-of-words models.
- The dataset is from February 2015 and limited to six US airlines, so vocabulary and topics may not generalise.
- Try fine-tuning a transformer (e.g. DistilBERT/RoBERTa) and compare against this classical baseline.
- Tune hyperparameters with a grid or randomized search and calibrate probabilities.

## Tech Stack

Python · pandas · NumPy · scikit-learn · NLTK · Gensim · Matplotlib · Seaborn · Streamlit · joblib

## Acknowledgements

- Dataset: CrowdFlower / Kaggle *Twitter US Airline Sentiment*.
- VADER: Hutto & Gilbert, *VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text* (2014).
- Built as part of the NLP curriculum at Red & White Skill Education.
