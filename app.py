import gradio as gr
import pandas as pd
import pickle
import numpy as np


with open("insurance_model.pkl", "rb") as f:
    model =pickle.load(f)


def predict_insurance_cost(age, sex, bmi, children, smoker, region):
    def get_bmi_category(bmi_val):
        if bmi_val < 18.5:
            return 'Underweight'
        elif 18.5 <= bmi_val < 25:
            return 'Normal Weight'
        elif 25 <= bmi_val < 30:
            return 'Overweight'
        else:
            return 'Obese'
    
    bmi_cat = get_bmi_category(bmi)
    

    input_df = pd.DataFrame([[age, sex, bmi, children, smoker, region, bmi_cat]],
    columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region', 'bmi_category'])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
   
    return f"Estimated Insurance Cost: ${prediction:,.2f}"

# Interface
inputs = [
    gr.Number(label="Age", value=30),
    gr.Radio(["male", "female"], label="Sex"),
    gr.Number(label="BMI", value=25.0),
    gr.Slider(0, 10, step=1, label="Number of Children"),
    gr.Radio(["yes", "no"], label="Smoker"),
    gr.Dropdown(["southwest", "southeast", "northwest", "northeast"], label="Region")
]

app = gr.Interface(
    fn=predict_insurance_cost,
    inputs=inputs,
    outputs="text",
    title="Medical Insurance Cost Predictor",
    description="Enter patient details to estimate annual medical insurance charges.",
    show_progress=True,
    flagging_mode="never"

    
)


app.launch(share=True)