# flask app
from flask import Flask, render_template, request
import numpy as np
import joblib
import pandas as pd
# from main1 import CkdML

app = Flask(__name__)
app.secret_key='aaaa'

# Load your model and scaler
model = joblib.load('ckd_model.pkl')
scaler = joblib.load('ckd_scaler.pkl')

# Optional: define mappings for categorical values
# categorical_map = {
#     'red_blood_cells': {'normal': 0, 'abnormal': 1},
#     'pus_cell': {'normal': 0, 'abnormal': 1},
#     'pus_cell_clumps': {'notpresent': 0, 'present': 1},
#     'bacteria': {'notpresent': 0, 'present': 1},
#     'hypertension': {'no': 0, 'yes': 1},
#     'diabetes_mellitus': {'no': 0, 'yes': 1},
#     'coronary_artery_disease': {'no': 0, 'yes': 1},
#     'appetite': {'good': 0, 'poor': 1},
#     'peda_edema': {'no': 0, 'yes': 1},
#     'aanemia': {'no': 0, 'yes': 1}
# }
categorical_map = {
    'red_blood_cells': {'normal': 0, 'abnormal': 1},
    'hypertension': {'no': 0, 'yes': 1}
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/dataset')
def dataset():
    return render_template('dataset.html')

@app.route('/distana1')
def distana1():
    return render_template('distana1.html')

@app.route('/distana2')
def distana2():
    return render_template('distana2.html')

@app.route('/compana')
def compana():
    return render_template('compana.html')

@app.route('/confmat')
def confmat():
    return render_template('confmat.html')

@app.route('/roc')
def roc():
    return render_template('roc.html')

@app.route('/rmse')
def rmse():
    return render_template('rmse.html')

@app.route('/modeval')
def modeval():
    return render_template('modeval.html')

@app.route('/pred')
def pred():
    # df=pd.read_csv('./kidney_disease.csv')
    # numerical_columns = ['age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', \
    #                      'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc',\
    #                           'htn', 'dm', 'cad', 'appet', 'pe', 'ane']

    # # Extract min/max for each feature
    # min_max_vals = {col: {'min': df[col].min(), 'max': df[col].max()} for col in numerical_columns}
    return render_template('pred.html') #, min_max=min_max_vals)

# @app.route('/predict', methods=['POST'])
# def predict():
#     try:
#         # Numeric features (ensure order matches model input)
#         numeric_features = [
#             'age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
#             'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium', 
#             'potassium', 'haemoglobin', 'packed_cell_volume',
#             'white_blood_cell_count', 'red_blood_cell_count'
#         ]
        
#         cat_features = list(categorical_map.keys())

#         # Collect all inputs
#         input_data = []

#         for feature in numeric_features:
#             value = request.form.get(feature)
#             input_data.append(float(value) if value else 0.0)

#         for feature in cat_features:
#             value = request.form.get(feature)
#             encoded_value = categorical_map[feature].get(value, 0)
#             input_data.append(encoded_value)

#         # Convert to numpy and reshape for prediction
#         input_array = np.array(input_data).reshape(1, -1)
#         input_scaled = scaler.transform(input_array)

#         prediction = model.predict(input_scaled)
#         # obj = CkdML()
#         # prediction, acc, y_probs = obj.modelPrediction(input_scaled)

#         if prediction[0] == 1:
#             result = "CKD Detected"
#         else:
#             result = "No CKD"    
#         #result = "CKD Detected" if prediction[0] == 1 else "No CKD"
#         print("Received features:", cat_features)
#         print("Received features:", numeric_features)
#         print("Length of features:", len(cat_features) + len(numeric_features))
#         return render_template('output.html',result=result)

#     except Exception as e:
#         return f"<h4>Error: {e}</h4>"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        numeric_features = ['blood_urea', 'serum_creatinine', 'haemoglobin',
                            'packed_cell_volume', 'blood_pressure']
        
        cat_features = ['red_blood_cells', 'hypertension']  # Must match keys in categorical_map

        input_data = []

        for feature in numeric_features:
            value = request.form.get(feature)
            input_data.append(float(value) if value else 0.0)

        for feature in cat_features:
            value = request.form.get(feature)
            encoded_value = categorical_map[feature].get(value.lower(), 0)
            input_data.append(encoded_value)

        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)

        result = "CKD Detected" if prediction[0] == 1 else "No CKD"

        return render_template('output.html', result=result)

    except Exception as e:
        print("Error in prediction:", e)
        return render_template('output.html', result="Prediction failed due to input error.")

if __name__ == '__main__':
    app.run(debug=True)