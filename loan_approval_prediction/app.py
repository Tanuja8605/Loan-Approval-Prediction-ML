from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
with open('loan_model.pkl', 'rb') as file:
    dt = pickle.load(file)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    property_area = request.form['Property_Area'].split(',')
    
    input_data = pd.DataFrame({
        'Gender': [int(request.form['Gender'])],
        'Married': [int(request.form['Married'])],
        'Dependents': [int(request.form['Dependents'])],
        'Education': [int(request.form['Education'])],
        'Self_Employed': [int(request.form['Self_Employed'])],
        'ApplicantIncome': [float(request.form['ApplicantIncome'])],
        'CoapplicantIncome': [float(request.form['CoapplicantIncome'])],
        'LoanAmount': [float(request.form['LoanAmount'])],
        'Loan_Amount_Term': [float(request.form['Loan_Amount_Term'])],
        'Credit_History': [int(request.form['Credit_History'])],
        'Property_Area_Semiurban': [int(property_area[0])],
        'Property_Area_Urban': [int(property_area[1])]
    })

    prediction = dt.predict(input_data)

    if prediction[0] == 'Y':
        result = 'Loan Approved'
    else:
        result = 'Loan Rejected'

    return render_template('index.html', prediction=result)


if __name__ == '__main__':
    app.run(debug=True)