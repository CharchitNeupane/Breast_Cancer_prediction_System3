from flask import Flask, request, render_template
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    features = request.form.get('feature')

    if not features:
        return render_template('index.html', message="No input provided")

    try:
        feature_list = [x.strip() for x in features.split(',')]
        np_features = np.array([feature_list], dtype=np.float32)

        prediction = model.predict(np_features)

        output = "cancerous" if prediction[0] == 1 else "not cancerous"

        return render_template('index.html', message=output)

    except Exception as e:
        return render_template('index.html', message=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
