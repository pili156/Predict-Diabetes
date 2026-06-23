from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model dan scaler yang sudah dilatih
model  = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil data dari form HTML
        features = [
            float(request.form['Pregnancies']),
            float(request.form['Glucose']),
            float(request.form['BloodPressure']),
            float(request.form['SkinThickness']),
            float(request.form['Insulin']),
            float(request.form['BMI']),
            float(request.form['DiabetesPedigreeFunction']),
            float(request.form['Age']),
        ]
        data = np.array([features])
        data_scaled = scaler.transform(data)
        prediction = model.predict(data_scaled)[0]
        proba = model.predict_proba(data_scaled)[0]

        result = 'DIABETES' if prediction == 1 else 'TIDAK DIABETES'
        confidence = f'{max(proba)*100:.1f}%'
        return render_template('index.html',
                               prediction=result,
                               confidence=confidence)
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
