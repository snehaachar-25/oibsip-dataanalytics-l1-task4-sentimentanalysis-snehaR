# oibsip-dataanalytics-l1-task4-sentimentanalysis-snehaR
Sentiment analysis of US airline tweets (positive, neutral, negative) using TF-IDF with Naive Bayes and Logistic Regression, plus a TextBlob baseline. Oasis Infobyte Data Analytics Internship, Level 1 Task 4.

# Sentiment Analysis: US Airline Tweets

**Internship:** Oasis Infobyte (OIBSIP) | **Track:** Data Analytics | **Level 1, Task 4**
**Author:** Sneha R

## Objective
Build machine learning models that classify tweets about US airlines as positive,
neutral or negative, to give insight into customer opinion.

## Dataset
- **Name:** Twitter US Airline Sentiment (Kaggle, Crowdflower)
- **Link:** https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- **Content:** 14,640 tweets about US airlines, labelled positive, neutral or negative
- **License:** CC BY-NC-SA 4.0 (verify on the Kaggle page)
- **Used columns:** `text`, `airline_sentiment`

## Tech Stack
Python, pandas, scikit-learn, NLTK, TextBlob, WordCloud, matplotlib, seaborn,
Jupyter Notebook (Google Colab)

## Approach
1. **Data inspection:** 188 duplicate tweets removed; 20 tweets with no words left
   after cleaning removed; 14,432 tweets used. Classes are imbalanced:
   62.9% negative, 21.2% neutral, 15.9% positive.
2. **Preprocessing:** lowercase, removed URLs, @mentions and punctuation,
   tokenisation (NLTK TweetTokenizer), stopword removal. Negations ("not",
   "no", "never") were kept on purpose.
3. **Features:** TF-IDF with unigrams and bigrams (10,000 features).
4. **Split:** 80/20 stratified train/test (11,545 / 2,887). The vectoriser was fitted
   on the training set only to avoid data leakage.
5. **Models:** Multinomial Naive Bayes and Logistic Regression, plus a TextBlob
   rule-based baseline.
6. **Evaluation:** accuracy, precision, recall, F1 and confusion matrix per model.
7. **Visualisation:** sentiment distribution bar chart and a word cloud per class.
8. **Error analysis:** the 5 most confident misclassifications.

## Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Naive Bayes | 0.745 | 0.769 | 0.567 | 0.610 |
| **Logistic Regression** | **0.782** | 0.762 | **0.655** | **0.692** |
| TextBlob (rule-based baseline) | 0.445 | 0.505 | 0.557 | 0.445 |

Per-class recall:

| Class | Naive Bayes | Logistic Regression |
|---|---|---|
| Positive | 0.436 | 0.577 |
| Neutral | 0.290 | 0.439 |
| Negative | 0.976 | 0.949 |

**Best model:** Logistic Regression. Both models are strong on negative tweets
but weaker on neutral and positive ones because of the class imbalance.

## Most Influential Words (Logistic Regression)
- **Negative:** not, hours, no, worst, hour, hold, hrs, delayed, nothing, luggage
- **Neutral:** hi, question, policy, dm, chance, possible
- **Positive:** thanks, great, thank, awesome, love, best, amazing, appreciate

## Error Analysis
629 of 2,887 test tweets (21.8%) were misclassified. Four of the five most
confident errors were short thank-you tweets (e.g. "@united thanks") labelled
neutral but predicted positive; the labels are ambiguous. The fifth was a neutral,
factual tweet containing negative words, predicted negative. Other causes are
sarcasm, mixed sentiment and very short tweets.

## Real-World Application
An airline could monitor tweets in real time, flag negative tweets for fast
customer-support response, and track which issues (delays, baggage, hold times)
drive complaints.

## Limitations
- Imbalanced data lowers recall on neutral and positive tweets.
- Bag-of-words models miss sarcasm and context. A transformer model could improve this.
- The preprocessing turns "can't wait" into "not wait", which is a known weakness of
  simple negation handling.

## Files
- `DataAnalytics_L1_Task4_SentimentAnalysis.ipynb`: full notebook
- `Tweets.csv`: dataset (optional; the Kaggle link is enough)

## How to Run
1. Open the notebook in Google Colab or Jupyter
2. Download `Tweets.csv` from the Kaggle link and upload it next to the notebook
3. Run all cells in order
