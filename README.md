# NLP in Practice: Task 1 — Resume Contact Extractor & IMDB Sentiment Classification (`#cl-ai-nlpclassification`)

Completed for the GTech µLearn Level 4 AI Interest Group (**NLP in Practice: Task 1**).

## Objective 1 — Regex Resume Contact Extractor
`resume_parser.py` parses 4 sample plain-text resumes in `sample_resumes/` using Python's `re` module to extract unique email addresses and international/Indian phone numbers into [`output.json`](./output.json).

## Objective 2 — IMDB Sentiment Classification Benchmark
`sentiment_analysis.py` loads the 50,000-row IMDB Movie Reviews dataset, strips HTML markup, and evaluates four approaches on a stratified 20,000-review benchmark (80/20 train-test split, TF-IDF unigrams + bigrams):

| Model | Accuracy | Precision (Pos) | Recall (Pos) | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| TextBlob (Lexicon Baseline) | 69.20% | 62.71% | 94.75% | 75.47% |
| Random Forest (`n=120`) | 82.05% | 80.64% | 84.35% | 82.45% |
| Multinomial Naive Bayes | 85.75% | 85.19% | 86.55% | 85.86% |
| **Linear SVM (`LinearSVC`)** | **88.38%** | **86.63%** | **90.75%** | **88.64%** |

### Key Takeaways
- Rule-based **TextBlob** skews heavily positive (`94.75%` recall, `62.71%` precision) because sarcasm and mixed movie critiques average out above zero polarity.
- **Linear SVM** on TF-IDF bigrams reaches **88.38% accuracy**, outperforming Naive Bayes (`85.75%`) and Random Forest (`82.05%`) on high-dimensional sparse text features.

### Visualizations
![Model Comparison](./plots/model_comparison.png)
![Confusion Matrices](./plots/confusion_matrices.png)

## How to Run
```bash
pip install -r requirements.txt
python resume_parser.py
python sentiment_analysis.py
```

Built by **Tejas KM** (ASIET, Ernakulam, Kerala).
