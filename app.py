
import gradio as gr
import joblib
import pandas as pd
import numpy as np

# Load model
pipeline = joblib.load('./model_pipe.pkl')




def predict_dengue(gender, ns1, area, area_type):
    # Start with basic inputs
    input_data = {
        'Gender': [1 if gender == 'Male' else 0],
        'NS1': [int(ns1)],
        **{f'Area_{a}': [1 if a == area else 0] for a in areas},
        **{f'AreaType_{t}': [1 if t == area_type else 0] for t in area_types}
    }

    X_pred = pd.DataFrame(input_data)
    
    # Prediction
    pred = pipeline.predict(X_pred)[0]
    prob = pipeline.predict_proba(X_pred)[0][1]

    return f"Prediction: {'Dengue Positive' if pred == 1 else 'Dengue Negative'}\nPositive Probability: {prob:.2%}"






# Flexible dropdowns from your data
areas = ['Badda', 'Banasree', 'Bangshal', 'Biman Bandar', 'Bosila', 'Cantonment', 'Chawkbazar', 'Demra', 
         'Dhanmondi', 'Gendaria', 'Gulshan', 'Hazaribagh', 'Jatrabari', 'Kadamtali', 'Kafrul', 'Kalabagan', 
         'Kamrangirchar', 'Keraniganj', 'Khilgaon', 'Khilkhet', 'Lalbagh', 'Mirpur', 'Mohammadpur', 
         'Motijheel', 'New Market', 'Pallabi', 'Paltan', 'Ramna', 'Rampura', 'Sabujbagh', 'Shahbagh', 
         'Sher-e-Bangla Nagar', 'Shyampur', 'Sutrapur', 'Tejgaon']
area_types = ['Undeveloped','Developed']  # Add others from your data

iface = gr.Interface(
    fn=predict_dengue,
    inputs=[
        gr.Dropdown(['Male', 'Female'], label='Gender'),
        gr.Dropdown([0,1], label='NS1'),
        gr.Dropdown(areas, label='Area'),
        gr.Dropdown(area_types, label='Area Type')
    ],
    outputs=gr.Textbox(label='Dengue Test Result'),
    title='Dengue Prediction Model (Leakage-Free)',
    description='Medical testing model using your cleaned pipeline.'
)

if __name__ == "__main__":
    iface.launch(
          # ✅ MUST HAVE
        server_port=7860,        # ✅ Default port
        share=False
    )