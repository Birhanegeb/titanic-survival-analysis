# InsightHub: Titanic Survival Analysis

An end-to-end data science project on the Titanic passenger dataset: exploring the data, cleaning it, training a survival prediction model, and presenting the results in an interactive dashboard.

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

The analysis uses the Kaggle training set: 891 passengers, 12 columns. from [Kaggle Titanic competition data page](https://www.kaggle.com/competitions/titanic/data)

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

### 1. Clone the repository

```bash
git clone https://github.com/Birhanegeb/titanic-survival-analysis.git
cd titanic-survival-analysis
```

### 2. Create a virtual environment and install the dependencies

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download the data

The dataset is not included in this repository. Download it from Kaggle:

1. Go to the [Kaggle Titanic competition data page](https://www.kaggle.com/competitions/titanic/data). You need a free Kaggle account.
2. Download the data and export it, I found Three datas for train, test and sample predictive
3. Create a `data/` folder in the project and put the files there, so its path is `data/train.csv`, just for this week train.csv is enouph for me.

### 4. Open and run the notebook

**In VS Code:** open `titanic_analysis.ipynb`, click **Select Kernel** in the top right and choose `.venv`, then click **Run All**.

Then choose **Run → Run All Cells**.

The notebook runs from top to bottom and saves its charts as PNG files in `images/`.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, Jupyter.
