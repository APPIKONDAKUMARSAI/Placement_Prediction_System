from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

# loading the trained model

df = 'placement_model.pkl'

with open(df, 'rb') as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route('/')

def home():
    return render_template('index.html')

@app.route('/predict', methods = ['POST'])

def predict():
    # extracting data from the form

    int_features = [float(x) for x in request.form.values()]
    final_features = [np.array(int_features)]

    # make prediction

    prediction = model.predict(final_features)

    output = 'Placed' if prediction[0] == 1 else 'Not Placed'

    return render_template('index.html', prediction_text = 'Prediction:{}'.format(output))

if __name__ == '__main__':
    app.run(debug = True)
