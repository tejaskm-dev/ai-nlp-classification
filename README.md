# NLP Classification & Resume Contact Parser

Two NLP scripts in Python:
1. `resume_parser.py` uses `re` to pull emails and phone numbers from the text resumes in `sample_resumes/` and saves them to `output.json`.
2. `sentiment_analysis.py` cleans the IMDB movie reviews dataset (`n=20,000` stratified split, 80/20 train/test) and compares TextBlob against TF-IDF + Naive Bayes, Linear SVM, and Random Forest.

## Sentiment Results

| Model | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| TextBlob | 69.20% | 62.71% | 94.75% | 75.47% |
| Random Forest | 82.05% | 80.64% | 84.35% | 82.45% |
| Multinomial Naive Bayes | 85.75% | 85.19% | 86.55% | 85.86% |
| Linear SVM | 88.38% | 86.63% | 90.75% | 88.64% |

TextBlob predicts positive too often on mixed reviews, whereas Linear SVM with unigram+bigram TF-IDF features hit 88.38% accuracy.

![Model Comparison](./plots/model_comparison.png)
![Confusion Matrices](./plots/confusion_matrices.png)

## Run
```bash
pip install -r requirements.txt
python resume_parser.py
python sentiment_analysis.py
```
