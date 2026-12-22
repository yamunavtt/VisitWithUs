
import json
import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_FILE, FEATURES


st.set_page_config(
    page_title="VisitWithUs",
    page_icon="🌴",
    layout="wide"
)


@st.cache_resource
def load_assets():

    model = joblib.load(MODEL_FILE)

    schema_file = MODEL_FILE.with_name(
        "app_schema.json"
    )

    schema = json.loads(
        schema_file.read_text()
    )

    return model, schema


model, schema = load_assets()

st.title("VisitWithUs")

st.subheader("Wellness Tourism Purchase Prediction")

st.caption(
    "Estimate customer purchase propensity "
    "following a sales interaction."
)


def input_field(name, label):

    if name in schema["numeric"]:

        limits = schema["numeric"][name]

        return st.number_input(
            label,
            min_value=limits["min"],
            max_value=limits["max"],
            value=limits["default"],
            key=name
        )

    options = schema["options"][name]

    if name in ["Passport", "OwnCar"]:

        return st.selectbox(
            label,
            options,
            format_func=lambda x: "Yes" if x == 1 else "No",
            key=name
        )

    return st.selectbox(
        label,
        options,
        key=name
    )


with st.form("customer_prediction"):

    left, right = st.columns(2)

    customer = {}

    with left:

        st.subheader("Customer Profile")

        customer["Age"] = input_field(
            "Age", "Age"
        )

        customer["Gender"] = input_field(
            "Gender", "Gender"
        )

        customer["Occupation"] = input_field(
            "Occupation", "Occupation"
        )

        customer["Designation"] = input_field(
            "Designation", "Designation"
        )

        customer["MaritalStatus"] = input_field(
            "MaritalStatus", "Marital status"
        )

        customer["MonthlyIncome"] = input_field(
            "MonthlyIncome", "Monthly income"
        )

        customer["CityTier"] = input_field(
            "CityTier", "City tier"
        )

        customer["OwnCar"] = input_field(
            "OwnCar", "Owns a car"
        )

    with right:

        st.subheader("Travel and Sales Preferences")

        customer["TypeofContact"] = input_field(
            "TypeofContact", "Contact type"
        )

        customer["DurationOfPitch"] = input_field(
            "DurationOfPitch", "Pitch duration"
        )

        customer["NumberOfFollowups"] = input_field(
            "NumberOfFollowups", "Number of follow-ups"
        )

        customer["PitchSatisfactionScore"] = input_field(
            "PitchSatisfactionScore", "Pitch satisfaction score"
        )

        customer["NumberOfPersonVisiting"] = input_field(
            "NumberOfPersonVisiting", "Number of travellers"
        )

        customer["NumberOfChildrenVisiting"] = input_field(
            "NumberOfChildrenVisiting", "Number of children"
        )

        customer["NumberOfTrips"] = input_field(
            "NumberOfTrips", "Number of trips"
        )

        customer["Passport"] = input_field(
            "Passport", "Has passport"
        )

        customer["PreferredPropertyStar"] = input_field(
            "PreferredPropertyStar", "Preferred property rating"
        )

    st.caption(
        "The product pitched is inferred from the designation "
        "using the relationship observed in the training dataset."
    )

    submitted = st.form_submit_button(
        "Predict Purchase",
        type="primary"
    )


if submitted:

    # Derive redundant feature using existing mapping
    customer["ProductPitched"] = (
        schema["designation_product_map"][
            customer["Designation"]
        ]
    )

    input_df = pd.DataFrame(
        [customer],
        columns=FEATURES
    )

    prediction = int(model.predict(input_df)[0])

    positive_index = list(model.classes_).index(1)

    score = float(
        model.predict_proba(input_df)[0][positive_index]
    )

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.success("Predicted outcome: Purchase")

    else:

        st.info("Predicted outcome: No purchase")

    st.metric(
        "Purchase model score",
        f"{score:.1%}"
    )

    st.write(
        "Product pitched:",
        customer["ProductPitched"]
    )

    st.caption(
        "The model score is not a calibrated purchase "
        "probability or a guarantee of customer behaviour."
    )
