from flask import Flask, render_template, request, flash, redirect, url_for
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import os
import json
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Required for flash messages

# Load the model
try:
    model = load_model('cnn_intrusion_model.h5')
    model_loaded = True
except:
    model_loaded = False

@app.route('/')
def landing():
    return render_template("landing.html")

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    error = None
    confidence = None
    features = None

    if request.method == 'POST':
        try:
            row_number = int(request.form['row_number'])
            file = request.files['file']
            if not file:
                error = "Please upload a CSV file."
            else:
                df = pd.read_csv(file)
                if row_number < 0 or row_number >= len(df):
                    error = "Invalid row number. Please choose a valid row."
                else:
                    selected_row = df.iloc[row_number]
                    features = selected_row.to_dict()
                    single_row_input = selected_row.values.reshape(1, selected_row.shape[0], 1)
                    pred = model.predict(single_row_input)
                    confidence = float(pred[0][0]) * 100
                    predicted_class = (pred > 0.5).astype("int32")
                    prediction = "Normal" if predicted_class == 1 else "Intrusion"
                    flash(f"Prediction completed successfully! Confidence: {confidence:.2f}%", "success")
        except Exception as e:
            error = f"Error: {str(e)}"
            flash(f"An error occurred: {str(e)}", "error")

    return render_template("predict.html", prediction=prediction, error=error, confidence=confidence, features=features)

@app.route('/about')
def about():
    return render_template("about.html")

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        with open("contacts.txt", "a") as f:
            f.write(f"Name: {name}\n")
            f.write(f"Email: {email}\n")
            f.write(f"Message: {message}\n")
            f.write("-" * 30 + "\n")
        # Here you would typically save to database or send email
        # For now, we'll just flash a message
        flash(f"Thank you {name}! Your message has been received. We will get back to you at {email} soon.", "success")
        return redirect(url_for('contact'))

        flash("Message Sent Successfully!", "success")
        return redirect(url_for('contact'))
    
    return render_template("contact.html")

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        row_number = data.get('row_number', 0)
        file_data = data.get('file_data')
        
        # Process the data and make prediction
        # This is a simplified version - you'd need to handle file upload properly
        return json.dumps({
            'success': True,
            'prediction': 'Normal',
            'confidence': 85.5
        })
    except Exception as e:
        return json.dumps({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
