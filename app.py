
import streamlit as st
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🔬",
    layout="wide"
)

@st.cache_resource
def load_model():

    data = load_breast_cancer()

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42
    )

    # Train using the complete educational dataset
    model.fit(data.data, data.target)

    return model, data

model, data = load_model()

st.title("🔬 Breast Cancer Prediction Dashboard")

st.write(
    "Enter the feature values below to get "
    "a machine learning model prediction."
)

st.warning(
    "Educational demonstration only. "
    "This application is not a medical diagnosis."
)

st.subheader("Enter Feature Values")

input_values = {}

col1, col2 = st.columns(2)

for i, feature in enumerate(data.feature_names):

    default_value = float(
        pd.Series(data.data[:, i]).median()
    )

    if i % 2 == 0:

        with col1:
            input_values[feature] = st.number_input(
                feature,
                value=default_value,
                format="%.4f"
            )

    else:

        with col2:
            input_values[feature] = st.number_input(
                feature,
                value=default_value,
                format="%.4f"
            )

if st.button("Predict", type="primary"):

    input_df = pd.DataFrame(
        [input_values],
        columns=data.feature_names
    )

    prediction = model.predict(input_df)[0]

    prediction_name = data.target_names[prediction]

    if prediction_name == "malignant":
        st.warning("Model prediction: Malignant")
    else:
        st.success("Model prediction: Benign")

    probabilities = model.predict_proba(input_df)[0]

    probability_df = pd.DataFrame({
        "Class": data.target_names,
        "Probability (%)": probabilities * 100
    })

    st.subheader("Prediction Probabilities")

    st.dataframe(
        probability_df,
        use_container_width=True
    )

    st.bar_chart(
        probability_df.set_index("Class")
    )

st.caption("Week 8 Machine Learning Capstone")
