"""The Predict tab: a form, input validation, and the prediction result."""
import pandas as pd
import streamlit as st

from validation import validate_inputs

YES_NO = ["Yes", "No"]
PHONE_LINES = ["Yes", "No", "No phone service"]
INTERNET_EXTRA = ["Yes", "No", "No internet service"]



def show_predict_page(model):
    st.header("Will this customer churn?")
    st.write("Fill in the customer's details and press **Predict**.")

    with st.form("customer_form"):
        st.subheader("Customer")
        col1, col2 = st.columns(2)  # on a phone the columns stack automatically
        gender = col1.selectbox("Gender", ["Female", "Male"])
        senior = col2.selectbox("Senior citizen", YES_NO, index=1)
        partner = col1.selectbox("Has a partner", YES_NO, index=1)
        dependents = col2.selectbox("Has dependents", YES_NO, index=1)

        st.subheader("Account")
        col1, col2 = st.columns(2)
        tenure = col1.number_input("Tenure (months)", min_value=0, max_value=72,
                                   value=None, step=1, placeholder="e.g. 12")
        contract = col2.selectbox("Contract", ["Month-to-month", "One year", "Two year"],
                                  index=None, placeholder="Choose...")
        monthly = col1.number_input("Monthly charges ($)", min_value=18.0, max_value=120.0,
                                    value=None, placeholder="e.g. 70.0")
        total = col2.number_input("Total charges ($)", min_value=0.0, max_value=9000.0,
                                  value=None, placeholder="e.g. 840.0")
        payment = col1.selectbox("Payment method",
                                 ["Electronic check", "Mailed check",
                                  "Bank transfer (automatic)", "Credit card (automatic)"],
                                 index=None, placeholder="Choose...")
        paperless = col2.selectbox("Paperless billing", YES_NO)

        st.subheader("Services")
        col1, col2 = st.columns(2)
        phone = col1.selectbox("Phone service", YES_NO)
        lines = col2.selectbox("Multiple lines", PHONE_LINES, index=1)
        internet = col1.selectbox("Internet service", ["DSL", "Fiber optic", "No"],
                                  index=None, placeholder="Choose...")
        security = col2.selectbox("Online security", INTERNET_EXTRA, index=1)
        backup = col1.selectbox("Online backup", INTERNET_EXTRA, index=1)
        protection = col2.selectbox("Device protection", INTERNET_EXTRA, index=1)
        support = col1.selectbox("Tech support", INTERNET_EXTRA, index=1)
        tv = col2.selectbox("Streaming TV", INTERNET_EXTRA, index=1)
        movies = col1.selectbox("Streaming movies", INTERNET_EXTRA, index=1)

        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if not submitted:
        return

    # Same column names and values as the Telco CSV, so the model understands them.
    values = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    errors = validate_inputs(values)
    if errors:
        for error in errors:
            st.error(error)
        return

    # One-row table -> churn probability from the saved pipeline.
    customer = pd.DataFrame([values])
    churn_probability = model.predict_proba(customer)[0, 1]
    show_result(churn_probability)


def show_result(churn_probability):
    st.subheader("Result")
    if churn_probability >= 0.5:
        st.error("**Churn**: this customer is likely to leave.")
        confidence = churn_probability
    else:
        st.success("**No Churn**: this customer is likely to stay.")
        confidence = 1 - churn_probability

    st.metric("Churn probability", f"{churn_probability:.0%}")
    st.progress(float(churn_probability), text=f"Churn probability: {churn_probability:.0%}")
    st.caption(f"The model is {confidence:.0%} confident in this answer.")
