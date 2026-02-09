# Credit Card Fraud Detection 🔒

A machine learning project to detect fraudulent credit card transactions using various classification algorithms. This project demonstrates how to handle imbalanced datasets and evaluate models appropriately using metrics beyond accuracy.

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)

## 🎯 Problem Statement

Credit card fraud is a significant problem affecting financial institutions and customers worldwide. The challenge lies in building a model that:
- Effectively identifies fraudulent transactions (high recall)
- Minimizes false alarms (good precision)
- Handles severe class imbalance (99.83% genuine vs 0.17% fraud transactions)

This project explores why traditional metrics like accuracy are misleading on imbalanced datasets and demonstrates best practices for fraud detection.

## 📊 Dataset

**Source:** [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud/)

**Dataset Characteristics:**
- **Total Transactions:** 284,807
- **Fraudulent Transactions:** 492 (0.17%)
- **Genuine Transactions:** 284,315 (99.83%)
- **Time Period:** 2-day period of European cardholders
- **Features:** 30 total
  - V1 to V28: PCA-transformed features (confidential)
  - Time: Seconds elapsed since first transaction
  - Amount: Transaction amount
  - Class: Target variable (1 = fraud, 0 = genuine)

## 🔍 Methodology

### 1. **Data Preprocessing**
```python
# Train-test split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=0
)
```

### 2. **Handling Class Imbalance**
Two approaches were compared:
- **Full Dataset:** Train on unbalanced data (213,236 genuine vs 369 frauds)
- **Downsampled Dataset:** Balance classes (369 genuine vs 369 frauds)

```python
# Downsampling genuine transactions
df_genu_downsampled = resample(
    df_genu, replace=False, 
    n_samples=len(df_fraud), 
    random_state=1
)
```

### 3. **Model Comparison**
Tested 8 different classifiers:
- Logistic Regression
- SVM (Linear and RBF kernels)
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors (k=5 and k=10)

### 4. **Evaluation Metrics**
Beyond accuracy, we evaluated models using:
- **Recall:** % of actual frauds detected (minimize missed frauds)
- **Precision:** % of predicted frauds that are actually frauds
- **F1-Score:** Harmonic mean of precision and recall
- **AUC-ROC:** Area under the Receiver Operating Characteristic curve

## 📈 Results

### Exercise 2: Random Forest Performance

#### On Full (Unbalanced) Dataset:
| Metric | Value |
|--------|-------|
| **Accuracy** | 0.9993 ⚠️ |
| **Recall** | 0.6504 |
| **Precision** | 0.9091 |
| **F1-Score** | 0.7583 |
| **AUC-ROC** | 0.9658 |

#### On Downsampled (Balanced) Dataset:
| Metric | Value |
|--------|-------|
| **Accuracy** | 0.9922 |
| **Recall** | 0.8618 ✅ |
| **Precision** | 0.1649 |
| **F1-Score** | 0.2768 |
| **AUC-ROC** | 0.9799 ✅ |

### Best Model Rankings:

```
Rank   Model               AUC-ROC  F1-Score  Recall  Use Case
────────────────────────────────────────────────────────────────────
  1    Random Forest       0.9799   0.2768    0.8618  ⭐ BEST OVERALL
  2    Gradient Boosting   0.9799   0.0960    0.9024  Best Recall
  3    SVM (Linear)        0.9200   0.4000    0.7398  Best F1-Score
```

## 🔑 Key Findings

### 1. **Why Downsampling Matters**
- ✅ **Recall improved by 21.14%** (From 65% to 86% fraud detection)
- ✅ **AUC-ROC improved by 1.41%** (0.9658 → 0.9799)
- Better fraud detection at minimal cost to other metrics

### 2. **Why Accuracy is Misleading**
- A naive model predicting "no fraud" for ALL transactions achieves **99.83% accuracy**
- The full dataset model's 99.93% accuracy masks poor fraud detection (65% recall)
- **Always use domain-appropriate metrics for imbalanced datasets**

### 3. **Random Forest Advantage**
- **Highest AUC-ROC (0.9799):** Best overall discriminative ability
- **Strong Recall (0.8618):** Catches 86% of frauds
- **Robust Performance:** Works well on both balanced and unbalanced data
- Recommended for production fraud detection systems

## 💻 Installation

### Requirements
- Python 3.8+
- See `requirements.txt`

### Setup
```bash
# Create virtual environment
python -m venv myenv

# Activate virtual environment
# On Windows:
myenv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Required Libraries
```
numpy>=2.4.2
pandas>=3.0.0
scikit-learn>=1.8.0
matplotlib>=3.10.8
scipy>=1.17.0
ipython>=9.10.0
jupyter>=2.0.0
```

## 🚀 Usage

### Run the Jupyter Notebook
```bash
jupyter notebook Credit.ipynb
```

### Key Sections in the Notebook

1. **Data Loading & Exploration**
   - Load credit card fraud dataset
   - Analyze class distribution
   - PCA variance visualization

2. **Data Preprocessing**
   - Train-test split with stratification
   - Optional downsampling of genuine transactions

3. **Model Building & Evaluation**
   - Train multiple classifiers
   - Compute confusion matrices
   - Evaluate using various metrics
   - Generate ROC curves

4. **Model Tuning**
   - Validation curves for hyperparameter optimization
   - Performance visualization

5. **Exercises & Solutions**
   - Exercise 1: Understanding imbalanced datasets
   - Exercise 2: Comparing full vs downsampled datasets
   - Bonus: Testing all classifiers

## 📊 Expected Output

When you run the notebook, you'll see:

```
Random Forest on FULL Dataset Results:
Accuracy  = 0.9993
Recall    = 0.6504    ← Only catches 65% of frauds!
Precision = 0.9091
F1-Score  = 0.7583
AUC-ROC   = 0.9658

Random Forest on DOWNSAMPLED Dataset Results:
Accuracy  = 0.9922
Recall    = 0.8618    ← Now catches 86% of frauds!
Precision = 0.1649
F1-Score  = 0.2768
AUC-ROC   = 0.9799
```

## 📁 Project Structure

```
Credit Fraud Detection/
├── Credit.ipynb                 # Main analysis notebook
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── Data/
    └── creditcard.csv          # Dataset (284,807 transactions)
```

## 🎓 Learning Outcomes

This project demonstrates:

✅ **Handling Imbalanced Datasets**
- Why simple resampling helps
- Trade-offs between different sampling strategies

✅ **Appropriate Metrics Selection**
- Limitations of accuracy on imbalanced data
- Using recall, precision, F1-score, and AUC-ROC

✅ **Model Comparison & Selection**
- Testing multiple algorithms
- Recommending models based on business requirements

✅ **Visualization & Interpretation**
- Confusion matrices
- ROC curves
- Validation curves

## 🔧 Customization

### Try Different Models
Uncomment different models in the notebook to test:
```python
# model = SVC(kernel='linear', C=1, gamma=0.001, probability=True)
# model = LogisticRegression(solver='liblinear', C=10)
# model = DecisionTreeClassifier(max_depth=8, random_state=1)
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=1)
# model = KNeighborsClassifier(n_neighbors=10, p=2)
# model = GradientBoostingClassifier()
```

### Adjust Downsampling Ratio
Modify the downsampling to keep more genuine transactions:
```python
df_genu_downsampled = resample(
    df_genu,
    n_samples=len(df_fraud) * 5,  # 5x more genuine than frauds
    random_state=1
)
```

## 📚 References

- Kaggle Dataset: https://www.kaggle.com/mlg-ulb/creditcardfraud/
- Scikit-learn Documentation: https://scikit-learn.org/
- Imbalanced Learning: https://imbalanced-learn.org/
- ROC Curves: https://en.wikipedia.org/wiki/Receiver_operating_characteristic

## 👨‍💻 Author

Created as an educational project on machine learning for imbalanced classification problems and fraud detection.

## 📝 License

This project uses the publicly available Kaggle Credit Card Fraud Dataset. Please refer to Kaggle's terms of use for dataset usage.

## 🤝 Contributing

Suggestions for improvements:
- Test additional sampling strategies (SMOTE, ADASYN)
- Implement ensemble methods with weighted voting
- Add feature importance analysis
- Optimize decision thresholds for business requirements
- Deploy as a REST API for real-time predictions

---

**Last Updated:** February 2026

For questions or improvements, feel free to open an issue or reach out!
