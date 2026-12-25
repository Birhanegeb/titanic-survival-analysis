"""InsightHub: interactive Titanic survival dashboard. Run with: streamlit run app.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from model_utils import FEATURES, load_model, passenger_features, predict_survival, prepare_uploaded

IMAGES_DIR = Path(__file__).parent / "images"
CLASS_NAMES = {1: "1st class", 2: "2nd class", 3: "3rd class"}
PORT_NAMES = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}

# Results on the 179 held-out test passengers, copied from the notebook (sections 21-24).
TEST_RESULTS = pd.DataFrame(
    {
        "Accuracy": [0.816, 0.821, 0.838],
        "Precision": [0.806, 0.784, 0.857],
        "Recall": [0.730, 0.784, 0.730],
        "5-fold CV accuracy": [0.801, 0.801, 0.827],
    },
    index=["Logistic regression", "Random forest (default)", "Tuned random forest (saved)"],
)

st.set_page_config(page_title="Titanic Survival Dashboard", page_icon="🚢", layout="wide")


@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
except FileNotFoundError:
    st.error("models/titanic_best_model.joblib was not found. Run the notebook first to train and save the model.")
    st.stop()

# ---------- Sidebar: model performance ----------
with st.sidebar:
    st.header("Model performance")
    st.write("Tuned random forest (`max_depth=7`, 300 trees), scored on **179 test passengers** it never saw in training.")
    saved = TEST_RESULTS.loc["Tuned random forest (saved)"]
    st.metric("Test accuracy", f"{saved['Accuracy']:.1%}")
    st.metric("Precision", f"{saved['Precision']:.1%}", help="Of the passengers predicted to survive, how many really did.")
    st.metric("Recall", f"{saved['Recall']:.1%}", help="Of the passengers who really survived, how many the model found.")
    st.caption("Sex was the strongest predictor in both models. See the *About the model* tab for details.")

# ---------- Header ----------
st.title("🚢 Titanic Survival Dashboard")
st.write(
    "Who was most likely to survive the Titanic, and how much did class, sex and age matter? "
    "This dashboard shows findings from 891 real passengers (Kaggle training data) and lets you try "
    "the trained model on a passenger of your own."
)

predict_tab, analysis_tab, batch_tab, model_tab = st.tabs(
    ["🔮 Predict a passenger", "📊 Analysis", "📁 Predict from a CSV", "🧠 About the model"]
)

# ---------- Live prediction ----------
with predict_tab:
    st.subheader("Describe a passenger")
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("Passenger class", [1, 2, 3], index=2, format_func=lambda c: CLASS_NAMES[c])
        sex = st.selectbox("Sex", ["female", "male"])
        age = st.slider("Age (years)", 0, 80, 28)
        fare = st.slider(
            "Fare paid (£)", 0.0, 515.0, 15.0, step=0.5,
            help="Median fares in the data: 1st class £60.29, 2nd £14.25, 3rd £8.05.",
        )
    with right:
        family_size = st.slider(
            "Family size on board", 1, 11, 1,
            help="Siblings/spouses + parents/children + the passenger. 1 means travelling alone.",
        )
        embarked = st.selectbox("Port of embarkation", list(PORT_NAMES), format_func=lambda port: PORT_NAMES[port])
        has_cabin = st.checkbox("Cabin number recorded", help="Cabins were mostly recorded for 1st-class passengers.")

    features = passenger_features(pclass, sex, age, fare, family_size, has_cabin, embarked)
    labels, probabilities = predict_survival(model, features)
    probability = float(probabilities[0])

    st.subheader("Prediction")
    if labels[0] == 1:
        st.success(f"**Survived**: {probability:.0%} predicted chance of survival")
    else:
        st.error(f"**Did not survive**: {probability:.0%} predicted chance of survival")
    st.progress(probability)
    st.caption(
        "The probability is the share of the forest's 300 trees that vote 'survived' (averaged). "
        "The model predicts 'Survived' when it is above 50%. This shows a pattern in the data, not a certainty."
    )
    with st.expander("Show the exact values sent to the model"):
        st.dataframe(features, hide_index=True)

# ---------- Earlier analysis ----------
with analysis_tab:
    st.subheader("What the data shows")
    st.markdown(
        "- **38.4%** of the 891 passengers survived.\n"
        "- **Sex mattered most:** 74.2% of women survived, compared with 18.9% of men.\n"
        "- **Class mattered too:** 63.0% survived in 1st class, 47.3% in 2nd and 24.2% in 3rd.\n"
        "- **Children aged 0 to 12** survived at 58.0%, compared with 38.9% of adults.\n"
        "- **Small families (2 to 4)** survived at 55 to 72%, people travelling alone at 30.4%.\n\n"
        "These are associations in the data, not proof of what caused survival."
    )
    col1, col2 = st.columns(2)
    col1.image(str(IMAGES_DIR / "survival_by_class.png"), caption="Survival rate by passenger class")
    col2.image(str(IMAGES_DIR / "age_distribution.png"), caption="Ages of the 714 passengers with a recorded age")
    col3, col4 = st.columns(2)
    col3.image(str(IMAGES_DIR / "survival_by_family_size.png"), caption="Survival rate by family size")
    col4.image(str(IMAGES_DIR / "correlation_heatmap.png"), caption="Correlation between numeric columns")

# ---------- Batch prediction from an uploaded CSV ----------
with batch_tab:
    st.subheader("Upload passengers and predict them all")
    st.write(
        "Upload a CSV in the Kaggle format (for example `data/test.csv`). It needs the columns "
        "`Pclass, Sex, Age, SibSp, Parch, Fare, Cabin, Embarked`. Missing ages and fares are filled with "
        "medians from the training data, and a missing port with Southampton, as in the notebook."
    )
    uploaded = st.file_uploader("Passenger CSV", type="csv")
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        try:
            batch_features, filled = prepare_uploaded(raw)
        except ValueError as err:
            st.error(str(err))
        else:
            batch_labels, batch_probs = predict_survival(model, batch_features)
            results = raw.copy()
            results.insert(0, "survival_probability", batch_probs.round(3))
            results.insert(0, "prediction", ["Survived" if p == 1 else "Did not survive" for p in batch_labels])

            c1, c2 = st.columns(2)
            c1.metric("Passengers", len(results))
            c2.metric("Predicted to survive", f"{batch_labels.mean():.1%}")
            if any(filled.values()):
                st.info("Filled in: " + ", ".join(f"{n} missing {col}" for col, n in filled.items() if n))
            st.dataframe(results, hide_index=True)
            st.download_button(
                "Download predictions as CSV", results.to_csv(index=False), "predictions.csv", "text/csv"
            )

# ---------- Model explanation ----------
with model_tab:
    st.subheader("How the models compare on the test set")
    st.dataframe(TEST_RESULTS.style.format("{:.1%}"))
    st.write(
        "The 891 labelled passengers were split into 712 for training and 179 for testing. "
        "The tuned random forest made 29 mistakes on the test set, compared with 32 to 33 for the other models, "
        "so it was saved and is used in this dashboard."
    )

    st.subheader("Which features mattered most")
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(importances.index, importances, color="steelblue")
    ax.set_xlabel("Importance (sums to 1)")
    ax.set_title("Feature importances of the saved model")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(
        "- **Sex** is the strongest predictor, in this model and in logistic regression.\n"
        "- **Class** and **family size** also matter in logistic regression, which is easier to interpret.\n"
        "- The forest scores **fare** and **age** highly, but this kind of importance favours numeric columns "
        "with many possible split points, so it overstates them."
    )
