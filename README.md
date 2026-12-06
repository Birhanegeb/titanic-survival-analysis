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

The project is built over four weeks. **Week 1 (exploratory data analysis) is complete.**

| Week | Focus | Status |
|---|---|---|
| 1 | Explore the dataset with pandas | ✅ Done |
| 2 | Clean the data and engineer features | Planned |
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

### Missing data to handle in Week 2

| Column | Missing | Percent |
|---|---|---|
| `cabin` | 687 | 77.1% |
| `age` | 177 | 19.9% |
| `embarked` | 2 | 0.2% |

### Charts

![Survival rate by passenger class](images/survival_by_class.png)

![Distribution of passenger ages](images/age_distribution.png)

![Correlation between numeric columns](images/correlation_heatmap.png)

## Project structure

```
titanic-survival-analysis/
├── data/                     # Kaggle CSV files (not in the repository, see setup)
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
3. Put the files in a `data/` folder in the project. week1 analysis uses only `data/train.csv`.

### 4. Open and run the notebook

open `titanic_analysis.ipynb`, click **Select Kernel** in the top right and choose `.venv`, then click **Run All**.

The notebook runs from top to bottom and saves its charts as PNG files in `images/`.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, Jupyter.
