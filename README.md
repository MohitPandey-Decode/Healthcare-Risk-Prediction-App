# Healthcare-Risk-Prediction-App
Healthcare Risk Prediction using Python, Logistic Regression and Streamlit

A Streamlit app that scores a patient as High Risk or Low Risk from age, length of stay and treatment cost, built on four relational healthcare tables. The project also documents a key finding: with these three features the model has no real predictive signal, and the repo shows how that was tested.

Data

Four CSV files, joined on their ID columns (200 patients in total):

Table	Rows	Contents
patients.csv	200	PatientID, Age, Gender, DiagnosisID, AdmissionDate, DischargeDate, OutcomeID, TreatmentCost
outcomes.csv	3	Recovered, Complicated, Deceased
diagnoses.csv	10	Hypertension, Diabetes, Heart Disease, Asthma, Stroke, COPD, Cancer, Arthritis, Kidney Disease, Liver Disease
labs.csv	200	LabID, PatientID, TestName, Result, NormalRange

Outcome split: Recovered 63, Complicated 68, Deceased 69.

Approach
Joined patients with outcomes and diagnoses on their IDs.
Engineered Length of Stay = discharge date minus admission date (1 to 169 days).
Defined the target: High Risk = Complicated or Deceased (68.5% of patients), Low Risk = Recovered.
Trained a Logistic Regression on Age, LengthOfStay, TreatmentCost (80/20 stratified split, random_state=42).
Deployed the model in a Streamlit app.
Results (honest evaluation)
Metric	Value
Test accuracy	67.5%
Majority-class baseline	67.5%
ROC AUC (test)	0.59
ROC AUC (5-fold cross-validation)	0.54

Reading: the model's accuracy equals the baseline of always predicting "High Risk"; it predicts "High Risk" for every patient and never "Low Risk". Correlations of the features with high-risk status are close to zero (Age -0.04, Length of Stay -0.05, Treatment Cost 0.09). Average age, stay and cost are also similar across the three outcomes. Trying other target definitions (Deceased only, Complicated only) gave ROC AUC between 0.48 and 0.53, again no better than chance.

Conclusion: age, length of stay and treatment cost do not separate outcomes in this dataset, so the app is a demonstration of the full pipeline (data to model to deployment), not a clinically useful risk tool.

Run the app
bash
pip install -r requirements.txt
streamlit run Risk_Model.py

The app loads the trained model from risk_model.pkl in the same folder.

Files
Risk_Model.py: Streamlit app
Risk_Model.ipynb: data preparation, model training and evaluation
risk_model.pkl: saved Logistic Regression model
requirements.txt: dependencies
Limitations and next steps
Only 200 patients, so results are noisy.
Features are limited to three; diagnosis, gender and lab results are not yet used.
Lab values in labs.csv do not match their stated normal ranges, so they need cleaning before use.
Next: add diagnosis and lab features, compare with tree-based models, and test on larger real-world data.
Author

Mohit Pandey | LinkedIn | GitHub
