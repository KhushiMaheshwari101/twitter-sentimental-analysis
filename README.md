# Twitter Sentiment Analysis

A machine learning project that classifies tweets as positive or negative using Logistic Regression and TF-IDF vectorization, trained on the Sentiment140 dataset containing 1.6 million tweets.

**Run on Google Colab:** [Open Notebook]
(https://colab.research.google.com/drive/1y6hXmmFq4xnbeoxNgXUWy9tFuF9eBKgW)

---

## Overview

This project builds a binary sentiment classifier for Twitter data. Raw tweet text is preprocessed through stemming and stopword removal, converted into numerical features using TF-IDF vectorization, and fed into a Logistic Regression model. The trained model is serialized and can be reloaded for inference on new tweets.

---

## Dataset

**Sentiment140** — Available on [Kaggle](https://www.kaggle.com/datasets/kazanova/sentiment140)

- 1.6 million tweets labeled as positive (1) or negative (0)
- Columns: target, id, date, flag, user, text

---

## Pipeline

1. **Data Loading** — Sentiment140 dataset loaded via Kaggle API
2. **Preprocessing** — Each tweet is cleaned using regex, lowercased, stemmed with Porter Stemmer, and filtered for stopwords
3. **Feature Extraction** — TF-IDF Vectorizer converts text to numerical feature vectors
4. **Model Training** — Logistic Regression trained on 80% of the data
5. **Evaluation** — Accuracy computed on both training and test sets
6. **Model Export** — Trained model saved as a `.sav` file using Pickle for reuse

---

## Features

- Text preprocessing pipeline with stemming and stopword removal
- TF-IDF based feature extraction
- Logistic Regression classifier
- Model persistence using Pickle
- Inference support for new, unseen tweets

---

## Tech Stack

| Technology | Purpose |
|-----------|---------|
| Pandas | Data loading and manipulation |
| NLTK | Stopword removal and stemming |
| Scikit-learn | TF-IDF vectorization, Logistic Regression, evaluation |
| NumPy | Array operations |
| Pickle | Model serialization |
| Google Colab | Execution environment |
| Python | Core language |

---

## Getting Started

**1. Open the notebook in Google Colab**

**2. Set up Kaggle API**

Upload your `kaggle.json` file to Colab, then run:
```python
!mkdir -p ~/.kaggle
!cp /kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```

**3. Download the dataset**
```python
!kaggle datasets download -d kazanova/sentiment140
```

**4. Run all cells**

The notebook will preprocess the data, train the model, evaluate accuracy, and save the trained model as `trained_model.sav`.

---

## Results

| Dataset | Accuracy |
|---------|---------|
| Training | ~79% |
| Test | ~77% |

---

## Project Structure

```
twitter-sentiment-analysis/
├── twitter_sentiment_analysis.ipynb
├── trained_model.sav               # Generated after running the notebook
└── README.md
```

---

## Author

**Khushi Maheshwari**

[GitHub](https://github.com/KhushiMaheshwari101)
