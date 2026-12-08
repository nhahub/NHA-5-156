"""Streamlit front end for the local readmission API.

Run with: streamlit run app/gui.py
"""
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st


def api_base_url() -> str:
    configured = os.environ.get("READMISSION_API_URL")
    if not configured:
        try:
            configured = st.secrets.get("READMISSION_API_URL")
        except st.errors.StreamlitSecretNotFoundError:
            configured = None
    return (configured or "http://127.0.0.1:8000").rstrip("/")


API_URL = api_base_url()

st.set_page_config(page_title="Readmission Review", page_icon="🏥", layout="wide")

def reset_review():
    for key in (
        "include_additional", "age_group", "time_in_hospital", "prior_inpatient",
        "discharge_destination", "prior_outpatient", "prior_emergency",
        "lab_procedures", "procedures", "number_diagnoses", "number_medications",
        "medication_changes", "medication_changed", "diabetes_med", "primary_diagnosis",
        "diabetes_medications",
    ):
        st.session_state.pop(key, None)


logo_col, reset_col = st.columns([5, 1.2])
with logo_col:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:12px;margin:4px 0 20px 0;">
          <svg width="44" height="44" viewBox="0 0 44 44" role="img" aria-label="Clinic logo">
            <rect x="1" y="1" width="42" height="42" rx="13" fill="#176B70"/>
            <path d="M22 11v22M11 22h22" stroke="white" stroke-width="5" stroke-linecap="round"/>
          </svg>
          <div>
            <div style="font-size:18px;font-weight:700;line-height:1.2;">CLINIC</div>
            <div style="font-size:11px;letter-spacing:1px;opacity:.72;">READMISSION REVIEW</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with reset_col:
    st.button("New review", on_click=reset_review, use_container_width=True)

st.title("Hospital Readmission Review")
st.caption("A simple review of 30-day readmission risk")


def post_prediction(payload: dict) -> dict:
    request = Request(
        f"{API_URL}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


form_col, guide_col = st.columns([1.8, 1], gap="large")
with form_col:
    with st.container(border=True):
        st.subheader("Encounter details")
        st.caption("Required fields are shown first. Optional details are only used when you choose to enter them.")
        include_additional = st.checkbox(
            "Enter additional encounter details", value=False, key="include_additional"
        )
        if not include_additional:
            st.info("If skipped, the API fills optional fields with its preset values. These can affect the model score.")

        with st.form("patient_form"):
            left, right = st.columns(2)

            with left:
                st.markdown("#### Current stay")
                age_label_to_value = {
                    "0–9": 1, "10–19": 2, "20–29": 3, "30–39": 4, "40–49": 5,
                    "50–59": 6, "60–69": 7, "70–79": 8, "80–89": 9, "90–99": 10,
                }
                age_label = st.selectbox("Age group", list(age_label_to_value), index=7, key="age_group")
                stay = st.number_input(
                    "Length of stay (days)", min_value=1, max_value=14, value=6,
                    help="Enter 1–14 days. Zero is outside the model's training data and is not accepted by the API.",
                    key="time_in_hospital",
                )

            with right:
                st.markdown("#### Visit history and discharge")
                previous_admissions = st.number_input(
                    "Prior inpatient visits", min_value=0, max_value=12, value=2,
                    key="prior_inpatient",
                )
                discharge_labels = {
                    "Home": 1,
                    "Another short-term hospital": 2,
                    "Left against medical advice": 7,
                    "Neonatal aftercare hospital": 10,
                    "Unavailable / unknown": 18,
                    "Federal health care facility": 27,
                    "Psychiatric hospital or unit": 28,
                }
                discharge_label = st.selectbox(
                    "Discharge destination", list(discharge_labels), key="discharge_destination"
                )

            if include_additional:
              with st.expander("Additional encounter details", expanded=True):
                c1, c2 = st.columns(2)
                with c1:
                    outpatient = st.number_input("Prior outpatient visits", 0, 42, 0, key="prior_outpatient")
                    emergency = st.number_input("Prior emergency visits", 0, 42, 0, key="prior_emergency")
                    lab_procedures = st.number_input("Laboratory procedures", 1, 132, 44, key="lab_procedures")
                    procedures = st.number_input("Procedures", 0, 6, 1, key="procedures")
                    diagnoses = st.number_input("Number of diagnoses", 3, 16, 8, key="number_diagnoses")
                with c2:
                    medications_count = st.number_input("Number of medications", 1, 81, 14, key="number_medications")
                    medication_changes = st.number_input("Medication dose changes", 0, 4, 0, key="medication_changes")
                    medication_changed = st.selectbox(
                        "Did medication change during the stay?", ["No", "Yes"], key="medication_changed"
                    )
                    diabetes_med = st.selectbox(
                        "Was diabetes medication prescribed?", ["Yes", "No"], key="diabetes_med"
                    )
                    diagnosis = st.selectbox(
                        "Primary diagnosis",
                        ["Circulatory", "Diabetes", "Digestive", "Genitourinary", "Injury",
                         "Musculoskeletal", "Neoplasms", "Other", "Respiratory"],
                        key="primary_diagnosis",
                    )
                medications = st.multiselect(
                    "Diabetes medications", ["insulin", "repaglinide"], key="diabetes_medications"
                )

            submitted = st.form_submit_button(
                "Review encounter", type="primary", use_container_width=True
            )

with guide_col:
    with st.container(border=True):
        st.subheader("About this review")
        st.write(
            "The model score helps prioritize encounters for review. "
            "It is not a diagnosis or a patient's probability of readmission."
        )
        st.divider()
        st.markdown("**What the result includes**")
        st.markdown("- Model score\n- Risk band\n- Review-threshold status")
        st.divider()
        st.caption(
            "Use clinical judgment. This project is an educational demonstration, "
            "not a validated clinical decision system."
        )


if submitted:
    payload = {
        "age": age_label_to_value[age_label],
        "time_in_hospital": int(stay),
        "number_inpatient": int(previous_admissions),
        "discharge_disposition_id": discharge_labels[discharge_label],
        "threshold": "recall60",
    }
    if include_additional:
        payload.update({
            "number_outpatient": int(outpatient),
            "number_emergency": int(emergency),
            "num_lab_procedures": int(lab_procedures),
            "num_procedures": int(procedures),
            "num_medications": int(medications_count),
            "number_diagnoses": int(diagnoses),
            "numchange": int(medication_changes),
            "change": int(medication_changed == "Yes"),
            "diabetes_med": int(diabetes_med == "Yes"),
            "primary_diagnosis": diagnosis,
            "medications": medications,
        })

    try:
        result = post_prediction(payload)
        st.divider()
        st.subheader("Review result")
        with st.container(border=True):
            score_col, band_col = st.columns(2)
            with score_col:
                st.metric("Model score", f"{result['risk_score']:.3f}")
            with band_col:
                st.metric("Risk band", result["risk_band"])
            if result["flagged"]:
                st.warning("This encounter meets the selected review threshold.")
            else:
                st.success("This encounter is below the selected review threshold.")
        st.caption("The score is not a probability or a medical diagnosis.")
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8")).get("detail", "Check the submitted values.")
        except (json.JSONDecodeError, UnicodeDecodeError):
            detail = "Check the submitted values."
        st.error(f"Could not submit the encounter: {detail}")
    except (URLError, TimeoutError, OSError):
        st.error("Could not connect to the prediction service. Make sure the API is running and try again.")
