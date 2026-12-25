
# AI-Powered Banking Fraud Detection & Risk Analytics

## Project Overview
This project uses Machine Learning to identify potentially fraudulent banking transactions and support transaction risk analysis.

A Random Forest classification model is trained using transaction data. SMOTE is used to address class imbalance, and Streamlit provides an interactive dashboard for real-time transaction predictions.

## Objectives
- Identify fraudulent banking transactions.
- Analyze genuine and fraudulent transaction patterns.
- Handle imbalanced transaction data using SMOTE.
- Evaluate machine learning model performance.
- Build an interactive fraud prediction dashboard.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Streamlit
- Joblib

## Machine Learning Model
Random Forest Classifier

## Project Features
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Categorical encoding
- Feature scaling
- SMOTE-based class balancing
- Model training and evaluation
- Confusion matrix visualization
- Feature importance analysis
- Interactive Streamlit dashboard
- Fraud probability prediction

## Model Evaluation
The model was evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Dashboard
The Streamlit dashboard allows users to enter transaction details and receive:
- Genuine or potential fraud classification
- Fraud probability percentage

## How to Run the Project

1. Clone or download the project.
2. Install the required libraries:

   pip install -r requirements.txt

3. Launch the dashboard:

   streamlit run app.py

4. Open the local URL displayed in the terminal.

## Project Structure

Banking_Fraud_Detection/
│
├── Dataset/
│   └── banking_fraud_working.csv
│
├── app.py
├── fraud_model.py
├── eda_analysis.py
├── inspect_dataset.py
├── requirements.txt
├── README.md
├── fraud_detection_model.pkl
├── fraud_scaler.pkl
├── label_encoders.pkl
├── feature_columns.pkl
├── confusion_matrix.png
├── feature_importance.png
└── fraud_vs_genuine_boxplot.png

## Conclusion
This project demonstrates how machine learning can support banking fraud detection through transaction analysis, predictive modelling, and interactive visualization.

## How to Run the Project

1. Install required libraries:
   pip install -r requirements.txt

2. Start the dashboard:
   streamlit run app.py

3. Open in browser:
   http://localhost:8501
