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

The project is built over four weeks. **Weeks 1 and 2 (exploratory data analysis, cleaning and feature engineering) are complete.**

| Week | Focus | Status |
|---|---|---|
| 1 | Explore the dataset with pandas | ✅ Done |
| 2 | Clean the data and engineer features | ✅ Done |
| 3 | Train and evaluate prediction models with scikit-learn | Planned |
| 4 | Streamlit dashboard and final write-up | Planned |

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

The cleaned data is saved as `data/titanic_clean.csv` (891 rows, 15 columns, no missing values) for modelling in Week 3. The fill values were calculated from all 891 passengers. In Week 3 they will be learned from the training data only, inside a scikit-learn pipeline, to avoid data leakage.

### Charts

![Survival rate by family size](images/survival_by_family_size.png)

![Fare distribution and outliers](images/fare_boxplot.png)

## Project structure

```
titanic-survival-analysis/
├── data/                     # Kaggle CSV files and titanic_clean.csv (not in the repository, see setup)
├── images/                   # Charts exported from the notebook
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
3. Put the files in a `data/` folder in the project. The analysis uses only `data/train.csv`.

### 4. Open and run the notebook

open `titanic_analysis.ipynb`, click **Select Kernel** in the top right and choose `.venv`, then click **Run All**.

The notebook runs from top to bottom. It saves its charts as PNG files in `images/` and writes the cleaned dataset to `data/titanic_clean.csv`.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, Jupyter.
