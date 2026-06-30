# Amazon Fine Food Reviews Sentiment Analysis

A beginner-friendly **Natural Language Processing (NLP)** project that predicts whether an Amazon Fine Food review expresses **positive** or **negative** sentiment using a TF-IDF + classical Machine Learning pipeline.

---

# Problem Statement

Given the text of a food product review (review title + review body), classify its sentiment as:

- **Positive**
- **Negative**

This is a **binary text classification** problem.

---

# Dataset

**Source**

## 📊 Dataset
- **Source:** Kaggle — [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

The original dataset contains more than **500,000 Amazon food reviews** collected over several years.

For this project, sentiment labels are created from the review ratings:

| Score | Label |
|--------|-------|
| 1-2 | Negative |
| 3 | Removed |
| 4-5 | Positive |

Reviews with **3-star ratings** are excluded because they represent neutral opinions.

---

## Features

| Column | Description |
|---------|-------------|
| Summary | Review title |
| Text | Review body |
| Score | Product rating (1–5) |

After preprocessing, a new column is created:

| Column | Description |
|---------|-------------|
| text | Summary + Text |
| label | positive / negative |

---

# Project Structure

```
Amazon Fine Food Reviews Sentiment Analysis/

│
├── data/
│   └── Reviews.csv
│
├── 01_EDA.ipynb
├── 02_Data_Cleaning.ipynb
├── 03_Model_Building.ipynb
│
├── utils.py
├── requirements.txt
└── README.md
```

Run notebooks in the following order:

```
01_EDA.ipynb

↓

02_Data_Cleaning.ipynb

↓

03_Model_Building.ipynb
```

---

# Exploratory Data Analysis (EDA)

The EDA notebook includes:

- Dataset overview
- Missing value analysis
- Duplicate detection
- Balanced Negative & Positive reviews
- Score distribution
- Label distribution
- Review length analysis
- Most frequent words
- Word Clouds
- Class balance visualization
 
---

# Data Cleaning

The following preprocessing steps are applied:

- Merge Summary and Text
- Remove missing values
- Remove duplicates
- Convert to lowercase
- Remove HTML tags
- Remove URLs
- Remove punctuation
- Remove numbers
- Remove extra spaces
- Tokenization
- Stopword removal
- Lemmatization

The cleaned text is stored in:

```
clean_text
```

---

# Feature Engineering

Text is converted into numerical vectors using:

- TF-IDF Vectorizer

Configuration:

- Maximum Features = 20,000
- N-grams = (1,2)
- English Stopwords removed

---

# Models

The following Machine Learning models are trained and compared:

- Multinomial Naive Bayes
- Complement Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (Linear SVM)
- Ridge Classifier
- Passive Aggressive Classifier

---

# Evaluation Metrics

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

An 80/20 stratified train-test split is used.

---

# Results

The exact performance depends on the sampled data and preprocessing pipeline.

Typically, TF-IDF combined with Logistic Regression achieves around **90%+ accuracy** on this binary sentiment classification task.

---

# Key Findings

- Product ratings can be effectively transformed into sentiment labels.
- Combining review titles with review bodies improves sentiment prediction.
- TF-IDF provides a strong baseline for classical NLP.
- Logistic Regression generally performs the best among traditional linear classifiers.
- Removing neutral reviews simplifies the classification task and improves model consistency.

---

# Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn

---

# Installation

```bash
pip install -r requirements.txt
```

---

# Run

```bash
jupyter notebook
```

Open the notebooks in order:

```
01_eda.ipynb

↓

02_data_cleaning.ipynb

↓

03_model_building.ipynb
```

---

# Future Improvements

Possible future enhancements include:

- Hyperparameter Optimization
- Word Embeddings (Word2Vec, GloVe)
- FastText
- Transformer Models (BERT, RoBERTa)
- Deep Learning (LSTM / BiLSTM)

---

# Author

Amazon Fine Food Reviews Sentiment Analysis

Natural Language Processing Project
