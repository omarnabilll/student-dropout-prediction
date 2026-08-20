import streamlit as st
import pandas as pd
import joblib


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)


# =========================================================
# LOAD SAVED MODEL AND PREPROCESSORS
# =========================================================

@st.cache_resource
def load_models():

    model = joblib.load("best_log_reg_model.pkl")
    ordinal_encoder = joblib.load("ordinal_encoder.pkl")

    # Your notebook saved the OneHotEncoder as encoder.pkl
    # If you renamed it to onehot_encoder.pkl, this also works.
    try:
        onehot_encoder = joblib.load("encoder.pkl")
    except FileNotFoundError:
        onehot_encoder = joblib.load("onehot_encoder.pkl")

    scaler = joblib.load("scaler.pkl")

    return model, ordinal_encoder, onehot_encoder, scaler


model, ordinal_encoder, onehot_encoder, scaler = load_models()


# =========================================================
# TITLE
# =========================================================

st.title("🎓 Student Dropout Prediction")

st.write(
    "Enter the student's information below to predict "
    "whether the student is at risk of dropping out."
)

st.divider()


# =========================================================
# STUDENT INFORMATION
# =========================================================

st.header("👨‍🎓 Student Information")

col1, col2 = st.columns(2)


# =========================================================
# COLUMN 1
# =========================================================

with col1:

    age = st.number_input(
        "Age",
        min_value=17.0,
        max_value=29.6,
        value=21.0,
        step=0.1
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    family_income = st.number_input(
        "Family Income",
        min_value=25000.0,
        value=29648.0,
        step=100.0
    )

    internet_access = st.selectbox(
        "Internet Access",
        ["Yes", "No"]
    )

    study_hours = st.number_input(
        "Study Hours per Day",
        min_value=0.5,
        max_value=8.98,
        value=4.01,
        step=0.01
    )

    attendance_rate = st.number_input(
        "Attendance Rate (%)",
        min_value=38.2,
        max_value=100.0,
        value=81.7,
        step=0.1
    )

    assignment_delay = st.number_input(
        "Assignment Delay (Days)",
        min_value=0,
        max_value=8,
        value=2,
        step=1
    )

    travel_time = st.number_input(
        "Travel Time (Minutes)",
        min_value=5.0,
        max_value=74.9,
        value=30.2,
        step=0.1
    )


# =========================================================
# COLUMN 2
# =========================================================

with col2:

    part_time_job = st.selectbox(
        "Part-Time Job",
        ["Yes", "No"]
    )

    scholarship = st.selectbox(
        "Scholarship",
        ["Yes", "No"]
    )

    stress_index = st.number_input(
        "Stress Index",
        min_value=1.0,
        max_value=10.0,
        value=5.5,
        step=0.1
    )

    cgpa = st.number_input(
        "CGPA",
        min_value=0.0,
        max_value=4.0,
        value=2.3,
        step=0.01
    )

    semester = st.selectbox(
        "Semester",
        ["Year 1", "Year 2", "Year 3", "Year 4"]
    )

    department = st.selectbox(
        "Department",
        ["Arts", "Business", "CS", "Engineering", "Science"]
    )

    parental_education = st.selectbox(
        "Parental Education",
        ["High School", "Bachelor", "Master", "PhD"]
    )


st.divider()


# =========================================================
# PREDICTION
# =========================================================

if st.button("🔮 Predict Dropout Risk", use_container_width=True):

    try:

        # -------------------------------------------------
        # 1. CREATE INPUT DATAFRAME
        # -------------------------------------------------

        input_data = pd.DataFrame({
            "Age": [age],
            "Gender": [gender],
            "Family_Income": [family_income],
            "Internet_Access": [internet_access],
            "Study_Hours_per_Day": [study_hours],
            "Attendance_Rate": [attendance_rate],
            "Assignment_Delay_Days": [assignment_delay],
            "Travel_Time_Minutes": [travel_time],
            "Part_Time_Job": [part_time_job],
            "Scholarship": [scholarship],
            "Stress_Index": [stress_index],
            "CGPA": [cgpa],
            "Semester": [semester],
            "Department": [department],
            "Parental_Education": [parental_education]
        })


        # -------------------------------------------------
        # 2. HANDLE MISSING NUMERICAL VALUES
        # -------------------------------------------------

        input_data["Family_Income"] = input_data[
            "Family_Income"
        ].fillna(29648.0)

        input_data["Study_Hours_per_Day"] = input_data[
            "Study_Hours_per_Day"
        ].fillna(4.01)

        input_data["Stress_Index"] = input_data[
            "Stress_Index"
        ].fillna(5.50)


        # -------------------------------------------------
        # 3. ORDINAL ENCODE PARENTAL EDUCATION
        # -------------------------------------------------

        input_data["Parental_Education"] = (
            ordinal_encoder.transform(
                input_data[["Parental_Education"]]
            )
        )


        # -------------------------------------------------
        # 4. ONE-HOT ENCODE CATEGORICAL FEATURES
        # -------------------------------------------------

        categorical_columns = [
            "Gender",
            "Internet_Access",
            "Part_Time_Job",
            "Scholarship",
            "Semester",
            "Department"
        ]

        encoded_array = onehot_encoder.transform(
            input_data[categorical_columns]
        )

        encoded_columns = onehot_encoder.get_feature_names_out(
            categorical_columns
        )

        encoded_data = pd.DataFrame(
            encoded_array,
            columns=encoded_columns,
            index=input_data.index
        )


        # -------------------------------------------------
        # 5. CREATE FINAL FEATURE DATAFRAME
        # -------------------------------------------------

        numerical_columns = [
            "Age",
            "Family_Income",
            "Study_Hours_per_Day",
            "Attendance_Rate",
            "Assignment_Delay_Days",
            "Travel_Time_Minutes",
            "Stress_Index",
            "CGPA",
            "Parental_Education"
        ]

        X_final = pd.concat(
            [
                input_data[numerical_columns],
                encoded_data
            ],
            axis=1
        )


        # -------------------------------------------------
        # 6. MAKE SURE FEATURE ORDER MATCHES TRAINING
        # -------------------------------------------------

        expected_features = [
            "Age",
            "Family_Income",
            "Study_Hours_per_Day",
            "Attendance_Rate",
            "Assignment_Delay_Days",
            "Travel_Time_Minutes",
            "Stress_Index",
            "CGPA",
            "Parental_Education",
            "Gender_Female",
            "Gender_Male",
            "Internet_Access_No",
            "Internet_Access_Yes",
            "Part_Time_Job_No",
            "Part_Time_Job_Yes",
            "Scholarship_No",
            "Scholarship_Yes",
            "Semester_Year 1",
            "Semester_Year 2",
            "Semester_Year 3",
            "Semester_Year 4",
            "Department_Arts",
            "Department_Business",
            "Department_CS",
            "Department_Engineering",
            "Department_Science"
        ]

        X_final = X_final.reindex(
            columns=expected_features,
            fill_value=0
        )


        # -------------------------------------------------
        # 7. SCALE THE INPUT
        # -------------------------------------------------

        X_scaled = scaler.transform(X_final)


        # -------------------------------------------------
        # 8. PREDICTION
        # -------------------------------------------------

        prediction = model.predict(X_scaled)[0]

        probability = model.predict_proba(X_scaled)[0][1]


        # -------------------------------------------------
        # 9. DISPLAY RESULT
        # -------------------------------------------------

        st.subheader("Prediction Result")

        if prediction == 1:

            st.error(
                "⚠️ High Dropout Risk"
            )

            st.write(
                f"Estimated dropout probability: "
                f"**{probability * 100:.2f}%**"
            )

            st.warning(
                "The model predicts that this student is at "
                "risk of dropping out."
            )

        else:

            st.success(
                "✅ Low Dropout Risk"
            )

            st.write(
                f"Estimated dropout probability: "
                f"**{probability * 100:.2f}%**"
            )

            st.info(
                "The model predicts that this student is "
                "unlikely to drop out."
            )


    except Exception as e:

        st.error(
            f"Prediction failed: {str(e)}"
        )