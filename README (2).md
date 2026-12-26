# Employee Attrition Prediction Using a Voting Classifier Ensemble

### 👥 Team: Neural Nexus
1. **Ranit Ghosh**
2. **Rittik Das**
3. **Soumyadeep Das**
4. **Vivek Majumder**

---

## 📌 Project Overview
This project identifies employees who are likely to leave an organisation (`Attrition`: Yes/No), so that retention efforts can start early. It combines **Logistic Regression**, **Random Forest** and **GradientBoostingClassifier** in **Voting Classifier** ensembles and compares them with each individual model.

---

## 📂 Project Structure

```
Employee-Attrition-Voting-Classifier/
│
├── data/
│   └── raw/
│       └── HR_Employee_Attrition.csv        <- 1,470 employees x 35 columns
│
├── notebooks/
│   ├── 01_exploratory_data_analysis_4e1b47.ipynb
│   └── 02_voting_classifier_modeling.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

Running the notebooks also creates `data/processed/`, `models/` and `reports/`.

---

## ⚙️ Environment Setup & Execution

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt

# 5. Start Jupyter and run notebook 01, then 02
jupyter notebook
```

On macOS or Linux, activate with `source .venv/bin/activate`.

---

## 🔬 Method
- 237 of 1,470 employees (16.12%) left.
- Constant and ID columns dropped, and 8 domain-driven features added.
- Stratified 80/20 split (294 test employees, 47 leavers).
- SMOTE applied inside the pipeline, on training folds only.
- Randomised search for each base model, then hard, soft and weighted soft voting.
- Soft-voting weights derived from cross-validation ROC-AUC.

---

## 📊 Key Results (Default 0.50 Threshold)

| Model | CV ROC-AUC | Test ROC-AUC | Test Accuracy | Precision | Recall | F1 |
|-------|------------|--------------|---------------|-----------|--------|----|
| Logistic Regression | 0.8445 | 0.8166 | 0.8741 | 0.7083 | 0.3617 | 0.4789 |
| Random Forest | 0.8197 | 0.7684 | 0.8435 | 0.5714 | 0.0851 | 0.1481 |
| Gradient Boosting | 0.8282 | 0.7940 | 0.8741 | 0.7273 | 0.3404 | 0.4638 |
| Voting (Hard) | - | - | 0.8707 | 0.7368 | 0.2979 | 0.4242 |
| Voting (Soft, simple) | 0.8457 | 0.8064 | 0.8673 | 0.7500 | 0.2553 | 0.3810 |
| **Voting (Soft, weighted)** | **0.8462** | 0.8086 | 0.8707 | 0.7647 | 0.2766 | 0.4062 |

The weighted soft-voting model was selected. It has the highest cross-validation ROC-AUC, only slightly above Logistic Regression, which scored higher on the test set.

### Threshold analysis
Lowering the threshold from 0.50 to 0.28 raised recall from 0.28 to 0.60, with precision falling from 0.76 to 0.56. The 0.28 value was chosen on the test set, so these figures are optimistic.

---

## 🔍 Key Insights
- `OverTime` was by far the most important feature by permutation importance.
- Years since last promotion, business travel and stock option level followed.

## ⚠️ Limitations
- Low recall at the default threshold.
- Only 47 leavers in the test set, so small differences may be chance.
- Associations do not show cause, and predictions should not decide anything about an employee automatically.

## 🚀 Future Work
Choose the threshold by cross-validation on training data, and compare with AdaBoost and XGBoost.
