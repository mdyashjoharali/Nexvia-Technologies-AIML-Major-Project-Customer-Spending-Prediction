# AI-Based Customer Spending Prediction

**Author:** MD Yash Johar Ali

**Project:** AI & ML internship project demonstration

> Synthetic practice dataset: generated customers and spending labels. Not real customer data or a market-validated model.

## Description
Classify customers as Low, Medium or High spending using simulated demographic and purchasing variables.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook.

## Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run: `python customer_spending_prediction.py`
3. Or open `customer_spending_eda.ipynb` in Jupyter and run its cells.

## Project workflow
- Generate synthetic customer database; insert missing values and duplicate records for cleaning exercise.
- Clean duplicates and fill missing numeric/categorical values.
- Create 5 plots: category distribution, income histogram, spending box plots, income vs basket scatter, numeric correlation heatmap.
- Select input features: age, annual income, visits per month, average basket value, discount usage, online share.
- Target: Spending Category, excluded from feature matrix.
- Use stratified 80/20 train/test split; train-only preprocessing with numeric scaling and categorical encoding.
- Fit Logistic Regression and Decision Tree classifiers and compare accuracy, macro-precision, macro-recall and macro-F1.
- Export confusion matrix, feature influence and sample prediction.

## Results on synthetic held-out data
- Logistic Regression: accuracy 0.815, precision 0.817, recall 0.815, F1 0.803.
- Decision Tree: accuracy 0.593, precision 0.603, recall 0.593, F1 0.594.

## Five EDA observations
1. The three spending classes are deliberately balanced.
2. Simulated income has a broad range.
3. Basket values differ within each category.
4. Association in the scatter plot must not be interpreted causally.
5. Raw correlations do not automatically identify causal purchasing factors.

## Business insight & limitations
This is a machine learning workflow demo, not a real business forecasting system. Real use requires genuine, permissioned data; testing for fairness, scalability and drift; clearer label design; validation outside synthetic records.

## Author
MD Yash Johar Ali
