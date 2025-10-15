import numpy as np
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load model and scaler
knn = joblib.load('iris_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        sepal_length = float(request.form['sepal_length'])
        sepal_width = float(request.form['sepal_width'])
        petal_length = float(request.form['petal_length'])
        petal_width = float(request.form['petal_width'])
    except ValueError:
        return render_template('index.html', prediction_text="Please enter valid numerical values.")
    
    # Prepare and scale input
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    scaled_features = scaler.transform(features)
    
    # Make prediction
    prediction = knn.predict(scaled_features)

    # Map to readable label and image
    species_map = {
        'Iris-setosa': 'Setosa',
        'Iris-versicolor': 'Versicolor',
        'Iris-virginica': 'Virginica'
    }
    predicted_species = species_map.get(prediction[0], "Unknown")

    species_image_map = {
        'Setosa': 'setosa.png',
        'Versicolor': 'versicolor.png',
        'Virginica': 'virginica.png'
    }
    flower_image = species_image_map.get(predicted_species, 'default.png')

    return render_template('index.html', 
                           prediction_text=f'The predicted species is: {predicted_species}',
                           flower_image=flower_image)

if __name__ == "__main__":
    app.run(debug=True)
