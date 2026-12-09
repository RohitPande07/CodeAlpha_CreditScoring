# Credit Scoring (CodeAlpha Task 1)

Predicts if a loan applicant is a good or bad credit risk.

Dataset: German Credit (downloaded automatically from OpenML).
Models: Logistic Regression, Decision Tree, Random Forest.

## How to run
    pip install -r requirements.txt
    python credit_scoring.py

If the download fails, get the CSV yourself and run `python credit_scoring.py data.csv`
(the target column must be called `class` with values good/bad).

## Output
- `results.csv` - accuracy, precision, recall, F1, ROC-AUC for each model
- `roc_curves.png` - ROC curve of the three models

## Results
(add your table here after running)

## Notes
- Bad credit is treated as the positive class, because missing a bad borrower costs more
  than wrongly rejecting a good one. So recall matters as much as accuracy.
- `class_weight="balanced"` is used because only about 30% of the data is bad credit.
