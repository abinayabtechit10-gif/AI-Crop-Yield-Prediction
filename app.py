
import pandas as pd
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)

with open("model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    crop = request.form['crop']
    area = float(request.form['area'])
    rainfall = float(request.form['rainfall'])
    temperature = float(request.form['temperature'])

    input_data = pd.DataFrame([{
        "Crop": crop,
        "Rainfall": rainfall,
        "Temperature": temperature,
        "Area": area
    }])

    prediction = model.predict(input_data)[0]

    return render_template(
        'result.html',
        prediction=round(prediction, 2)
    )


if __name__ == '__main__':
    app.run(debug=True)
