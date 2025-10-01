import gradio as gr
from tensorflow.keras.models import load_model
import pickle
import numpy as np

# Load Keras model
model = load_model("purchase_model.h5")

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Prediction function
def predict_purchase(gender, age, income):
    X_new = np.array([[gender, age, income]])
    X_scaled = scaler.transform(X_new)
    pred_prob = model.predict(X_scaled)
    prediction = int((pred_prob > 0.5).astype(int)[0][0])
    return {"prediction": prediction, "probability": float(pred_prob[0][0])}

# Gradio interface
iface = gr.Interface(
    fn=predict_purchase,
    inputs=[
        gr.Radio([0, 1], label="Gender (0=Female, 1=Male)"),
        gr.Number(label="Age"),
        gr.Number(label="Income")
    ],
    outputs=gr.JSON(),
    title="Purchase Prediction",
    description="Predict whether a user will purchase or not"
)

# Launch the interface
iface.launch(share=True)
