
import gradio as gr
import pandas as pd
import joblib

# Load the trained machine learning pipeline
model = joblib.load("loan_approval_svm.pkl")


def predict_loan(
    no_of_dependents,
    education,
    self_employed,
    income_annum,
    loan_amount,
    loan_term,
    cibil_score,
    residential_assets_value,
    commercial_assets_value,
    luxury_assets_value,
    bank_asset_value
):
    applicant = {
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }

    prediction = model.predict(pd.DataFrame([applicant]))[0]

    return f"Predicted Loan Status: {prediction}"


with gr.Blocks(title="Loan Approval Prediction") as demo:

    gr.Markdown("# Loan Approval Prediction System")
    gr.Markdown("Enter applicant details to predict the likely loan status.")

    with gr.Row():
        no_of_dependents = gr.Number(label="Number of Dependents", value=2, precision=0)
        education = gr.Dropdown(["Graduate", "Not Graduate"], label="Education", value="Graduate")
        self_employed = gr.Dropdown(["Yes", "No"], label="Self Employed", value="No")

    with gr.Row():
        income_annum = gr.Number(label="Annual Income", value=6000000)
        loan_amount = gr.Number(label="Loan Amount", value=2500000)
        loan_term = gr.Number(label="Loan Term (Years)", value=10, precision=0)

    with gr.Row():
        cibil_score = gr.Number(label="CIBIL Score", value=750, precision=0)
        residential_assets_value = gr.Number(label="Residential Assets Value", value=4000000)

    with gr.Row():
        commercial_assets_value = gr.Number(label="Commercial Assets Value", value=2000000)
        luxury_assets_value = gr.Number(label="Luxury Assets Value", value=1000000)
        bank_asset_value = gr.Number(label="Bank Asset Value", value=1500000)

    predict_button = gr.Button("Predict Loan Status")
    output = gr.Textbox(label="Prediction Result")

    predict_button.click(
        fn=predict_loan,
        inputs=[
            no_of_dependents, education, self_employed,
            income_annum, loan_amount, loan_term, cibil_score,
            residential_assets_value, commercial_assets_value,
            luxury_assets_value, bank_asset_value
        ],
        outputs=output
    )


if __name__ == "__main__":
    demo.launch()
