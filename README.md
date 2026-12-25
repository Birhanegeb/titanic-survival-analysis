# InsightHub: Titanic Survival Analysis

> Built during the **SkillMe Data Science Internship** ( 1 Month remote) as the project *InsightHub: Interactive Data Intelligence & ML Dashboard*.

## Mission

Turn raw data into decisions people can explore themselves.

InsightHub follows the full life cycle of a real data science project on a single dataset: asking a clear question, understanding and cleaning messy data, building a model that makes predictions, and delivering the results as an interactive dashboard that anyone can use in a browser, with no code required.

The Titanic passenger data is the starting point: 891 real passengers, with missing values, skewed columns and strong patterns to uncover. Every finding in this project is based on the actual numbers in the analysis, and every step is documented so that it can be reproduced from scratch.

## What this project demonstrates

- **Exploratory data analysis:** inspecting data quality, finding missing values and comparing groups with pandas
- **Data cleaning and feature engineering:** documented, repeatable decisions for missing values, outliers and new features
- **Machine learning:** training and comparing models with scikit-learn, evaluated honestly on held-out test data
- **Communication:** clear charts, written findings and an interactive Streamlit dashboard

## Progress

The project is built over four weeks. **All four weeks are complete.**

| Week | Focus | Status |
|---|---|---|
| 1 | Explore the dataset with pandas | ✅ Done |
| 2 | Clean the data and engineer features | ✅ Done |
| 3 | Train and evaluate prediction models with scikit-learn | ✅ Done |
| 4 | Streamlit dashboard and final write-up | ✅ Done |

## The question

Who was most likely to survive the Titanic disaster, and how much did passenger class, sex and age matter?

## Week 1 findings

The analysis uses the training set from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data): 891 passengers, 12 columns.

- **Overall:** 38.4% of passengers survived.
- **Sex was the biggest factor:** 74.2% of women survived, compared with 18.9% of men.
- **Class mattered too:** survival fell from 63.0% in 1st class to 47.3% in 2nd and 24.2% in 3rd.
- **Class and sex together:** women survived at a higher rate than men in every class. The best-surviving group was 1st-class women (96.8%) and the worst was 3rd-class men (13.5%).
- **Age:** of the 714 passengers with a recorded age, the median was 28 and most were between 20 and 40.
- **Correlations:** among the numeric columns, passenger class (-0.34) and fare (+0.26) have the strongest relationships with survival. Class and fare are strongly related to each other (-0.55).

These are associations in the data, not proof of what caused survival.

### Charts

![Survival rate by passenger class](images/survival_by_class.png)

![Distribution of passenger ages](images/age_distribution.png)

![Correlation between numeric columns](images/correlation_heatmap.png)

## Week 2: Cleaning and feature engineering

All cleaning is done by a single `clean_data(df)` function, which returns a new DataFrame and leaves the raw data untouched. The raw data had 866 missing values. The cleaned data has none, and all 891 passengers are kept.

### Cleaning decisions

| Column | Missing | Decision | Reason |
|---|---|---|---|
| `age` | 177 (19.9%) | Filled with the median age for the passenger's class and sex | Age is skewed and varies by class. The medians ranged from 21.5 (3rd-class women) to 40 (1st-class men), a gap that one overall median of 28 would hide. |
| `embarked` | 2 (0.2%) | Filled with the most common port (`S`) | Only 2 rows; 72.4% of passengers boarded at Southampton. |
| `cabin` | 687 (77.1%) | Replaced with a `has_cabin` flag (1/0) | Too sparse to fill reliably. |
| `fare` | – | Outliers kept | 116 fares were above the IQR threshold of 65.63, but 104 of them were 1st-class tickets. These are real prices, not errors. |

New features: `family_size` (siblings/spouses + parents/children + self), `is_alone` and `has_cabin`. `sex` and `embarked` were converted to 0/1 columns with `pd.get_dummies`.

### Week 2 findings

- **Family size matters, but not in a straight line:** passengers in small families of 2 to 4 survived at 55–72%. The rate was 30.4% for those travelling alone and 16.1% for families of 5 or more. 537 of 891 passengers (60.3%) travelled alone.
- **Recorded cabin:** 66.7% of passengers with a recorded cabin survived, compared with 30.0% without. This overlaps strongly with class, because cabins were mostly recorded for 1st-class passengers.
- **Age groups:** 58.0% of children aged 0–12 survived, compared with 38.9% of adults. Age had almost no linear correlation with survival (-0.08), but grouping shows a clear advantage for young children.
- **Sanity check:** re-running the Week 1 analysis on the cleaned data gave exactly the same survival rates by class and sex.

The cleaned data is saved as `data/titanic_clean.csv` (891 rows, 15 columns, no missing values) for modelling in Week 3. The age fill values were calculated from all 891 passengers. Week 3 notes the small leak this causes.

### Charts

![Survival rate by family size](images/survival_by_family_size.png)

![Fare distribution and outliers](images/fare_boxplot.png)

## Week 3: Training and evaluating models

Two classifiers were trained on `data/titanic_clean.csv` with nine features: `pclass`, `sex_male`, `age`, `fare`, `family_size`, `is_alone`, `has_cabin`, `embarked_Q` and `embarked_S`.

### Train/test split

`data/test.csv` has no `survived` column, so it cannot be used to measure accuracy, precision or recall. Instead, the 891 labelled passengers were split with `train_test_split(X, y, test_size=0.2, random_state=42)` into **712 training** and **179 test** passengers. `assert` checks confirm that no passenger appears in both sets. For logistic regression, the `StandardScaler` sits inside a pipeline, so it is fitted on the training data only.

### Results on the 179 test passengers

| Model | Accuracy | Precision | Recall | Training accuracy | 5-fold CV accuracy |
|---|---|---|---|---|---|
| Logistic regression | 81.6% | 80.6% | 73.0% | 80.1% | 80.1% |
| Random forest (default, 200 trees) | 82.1% | 78.4% | 78.4% | 98.3% | 80.1% |
| **Tuned random forest** (`max_depth=7`, 300 trees) | **83.8%** | **85.7%** | 73.0% | 90.4% | 82.7% |

![Confusion matrices for both models](images/confusion_matrices.png)


### Which model performed better?

The default random forest beat logistic regression by only one passenger on the test set (82.1% vs 81.6%), but it found more survivors (recall 78.4% vs 73.0%). Logistic regression was more precise (80.6% vs 78.4%). The forest scored 98.3% on its own training data, which shows it memorised much of it, and both models had the same 80.1% cross-validation accuracy, so the two default models are effectively tied. A simple linear model already captures the main pattern (sex, class, family size). As a stretch goal, `GridSearchCV` limited the tree depth to 7. This reduced the overfitting and gave the best result: 83.8% accuracy and 85.7% precision, with 29 test mistakes compared with 32–33 for the other models. This tuned forest is the saved model.

### Which features mattered most?

![Logistic regression coefficients and random forest feature importances](images/feature_importance.png)

- **Sex is the strongest predictor in both models:** its logistic regression coefficient is -1.25 and its forest importance is 0.265.
- In logistic regression, class (-0.63), family size (-0.61) and age (-0.42) follow.
- The forest ranks `fare` and `age` almost level with sex. Impurity-based importance favours continuous columns with many split points, so these values overstate how much fare and age matter.

### Saved model

The best model is saved with `joblib.dump` to `models/titanic_best_model.joblib`. The notebook reloads it with `joblib.load`, checks that it gives identical predictions on the test set, and uses it to predict the 418 passengers in `data/test.csv` (saved as `data/submission.csv`). Missing ages and fares in `test.csv` are filled with values learned from the training passengers only.

**Limitation:** the age medians in `titanic_clean.csv` were calculated in Week 2 from all 891 passengers, including the 179 later used for testing. This is a small leak, because it only affects the fill value for the missing ages.

## Week 4: Interactive dashboard

The Streamlit dashboard (`app.py`) puts the findings and the saved model in the browser, with no code needed to use it. The sidebar always shows the model's test accuracy, precision and recall. See [How to run the dashboard](#how-to-run-the-dashboard) to try it.

### Predict a passenger

Choose a class, sex, age, fare, family size, port and whether a cabin was recorded. The prediction and the chance of survival update with every change.

![Predict a passenger tab with the passenger inputs and a survival prediction](images/dashboard_predict.png)

### Analysis

The main findings from Weeks 1 and 2, with their charts.

![Analysis tab with key findings and charts](images/dashboard_analysis.png)

### Predict from a CSV

Upload a CSV in the Kaggle format to predict every passenger at once, then download the results. Missing ages, fares and ports are filled in as in the notebook, and files with missing columns or invalid values get a clear error message. The screenshot shows `data/test.csv`: 418 passengers, of whom 32.8% are predicted to survive.

![Predict from a CSV tab with predictions for 418 passengers](images/dashboard_batch.png)

### About the model

A comparison of the three models on the test set, and the feature importances of the saved model.

![About the model tab with the model comparison and feature importances](images/dashboard_model.png)

## Project structure

```
titanic-survival-analysis/
├── data/                     # Kaggle CSV files and titanic_clean.csv (not in the repository, see setup)
├── images/                   # Charts from the notebook and dashboard screenshots
├── models/                   # Saved best model (titanic_best_model.joblib)
├── app.py                    # Streamlit dashboard
├── model_utils.py            # Model loading, feature building and prediction for the dashboard
├── titanic_analysis.ipynb    # Main analysis notebook
├── requirements.txt          # Python dependencies
└── README.md
```

## How to run the notebook

### 1. Clone the repository from my github:

```bash
git clone https://github.com/Birhanegeb/titanic-survival-analysis.git
cd titanic-survival-analysis
```

### 2. Create a virtual environment and install the dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download the data

The dataset is not included in this repository. Download it from Kaggle:

1. Go to the [Kaggle Titanic competition data page](https://www.kaggle.com/competitions/titanic/data)
2. Download the data. It contains three files: `train.csv`, `test.csv` and `gender_submission.csv`.
3. Put the files in a `data/` folder in the project. The analysis and models are built from `data/train.csv`. `data/test.csv` is used only at the end, for predictions with the saved model.

### 4. Open and run the notebook

open `titanic_analysis.ipynb`, click **Select Kernel** in the top right and choose `.venv`, then click **Run All**.

The notebook runs from top to bottom. It saves its charts as PNG files in `images/`, writes the cleaned dataset to `data/titanic_clean.csv`, saves the best model to `models/titanic_best_model.joblib` and writes the predictions for `data/test.csv` to `data/submission.csv`.

## How to run the dashboard

Follow steps 1 and 2 above, then run this from the project folder with the virtual environment activated:

```bash
streamlit run app.py
```

It opens in your browser at `http://localhost:8501`. The dashboard needs the saved model, `models/titanic_best_model.joblib`. If the file is missing, run the notebook first to create it.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, joblib, Jupyter, Streamlit.
