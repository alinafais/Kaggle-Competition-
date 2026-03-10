# Tweet Physical Activity Classifier

A tweet classification system built for a Kaggle-style competition to identify 
whether a tweet describes the tweeter performing moderate-to-high physical activity.

## Task

- **Class 1**: Tweeter is doing or describing how they feel about a physical activity  
- **Class 0**: Tweet mentions an activity term but tweeter is not doing it  
  (e.g. "watching the game", "Star Wars marathon")

## Results

| Model | Validation F1 |
|---|---|
| TF-IDF + Logistic Regression (Baseline) | 0.6466 |
| Linear SVM + TF-IDF | 0.6465 |
| Regularized LogReg (Grid Search) | 0.6678 |
| LinearSVC + Word & Char TF-IDF | 0.6771 |
| Twitter-RoBERTa (fine-tuned) | **0.8029** |

**Kaggle Public Score: 0.854 — Rank #3**  
**Kaggle Username: AlinaaFai**

## Best Model

`cardiffnlp/twitter-roberta-base` fine-tuned on 4,000 labeled tweets.

- Pretrained on 58M tweets — native understanding of hashtags, slang, emoji
- Weighted CrossEntropyLoss for class imbalance handling
- Decision threshold tuned to 0.69 on validation set (vs default 0.50)
- Training: lr=1e-5, 6 epochs, warmup_ratio=0.1, weight_decay=0.01

## Repository Structure
```
├── LHS712_W26_ActivityTweet_Classifier.ipynb   # Full Colab notebook
├── submission.csv                              # Kaggle submission file
├── Report.docx    
└── README.md
```

## Data

Dataset files are included in this repository:

| File | Description |
|---|---|
| `WN26_PA_training_tweets.txt` | 4,000 labeled training tweets |
| `WN26_PA_training_labels.txt` | Training labels (0 or 1) |
| `WN26_PA_test_tweets.txt` | 1,000 unlabeled test tweets |
| `WN26_PA_training_tweets_skew10.txt` | Skewed dataset (~10% positive) |
| `WN26_PA_training_labels_skew10.txt` | Skewed dataset labels |
| `WN26_sample_output.txt` | Sample submission format |

## How to Run

1. Open `LHS712_W26_ActivityTweet_Classifier.ipynb` in Google Colab
2. Enable GPU: Runtime → Change runtime type → T4 GPU
3. Upload the dataset files when prompted
4. Run all cells in order

## Dataset

- 4,000 labeled training tweets
- 1,000 unlabeled test tweets  
- Skewed dataset (~10% positive) for imbalance experiments
- Source: University of Michigan (NLP)

## Tech Stack

Python · HuggingFace Transformers · PyTorch · scikit-learn · 
imbalanced-learn · pandas · Google Colab

Tweet classifier for physical activity detection. Fine-tuned Twitter-RoBERTa 
achieving 0.854 F1 (Rank #3 on Kaggle leaderboard). Built using TF-IDF baselines, Grid Search tuning, SMOTE imbalance handling, and 
transformer fine-tuning.
The dataset is derived from a current research project on identifying sedentary and physical activity mentions in tweets.


