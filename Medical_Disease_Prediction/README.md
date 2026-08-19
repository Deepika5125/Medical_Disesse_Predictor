# 🩺 Medical Disease Prediction System

## 📌 Project Overview

The Medical Disease Prediction System is a Machine Learning-based application that predicts the likelihood of heart disease using patient health parameters. The project performs data preprocessing, exploratory data analysis (EDA), model training, evaluation, and real-time prediction through an interactive Streamlit dashboard.

This project demonstrates an end-to-end Machine Learning workflow and is suitable for academic, portfolio, and resume purposes.

---

## 🚀 Features

* Predicts heart disease risk using patient medical data
* Interactive Streamlit dashboard
* Data preprocessing and feature scaling
* Exploratory Data Analysis (EDA)
* Multiple Machine Learning models comparison
* Model performance evaluation
* Probability-based prediction results
* Trained model persistence using Joblib

---

## 🛠️ Tech Stack

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Joblib
* Streamlit

### Machine Learning Algorithms

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)

---

## 📂 Project Structure

```text
Medical_Disease_Prediction/
│
├── dataset/
│   └── disease.csv
│
├── models/
│   ├── disease_model.pkl
│   └── scaler.pkl
│
├── notebook/
│   └── Disease_Prediction.ipynb
│
├── screenshots/
│   ├── home.png
│   ├── prediction.png
│   └── result.png
│
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

The project uses the Heart Disease Dataset containing medical attributes such as:

* Age
* Gender
* Chest Pain Type
* Blood Pressure
* Cholesterol Level
* Fasting Blood Sugar
* ECG Results
* Maximum Heart Rate
* Exercise Induced Angina
* ST Depression
* Number of Major Vessels
* Thalassemia

Target Variable:

* 0 → No Heart Disease
* 1 → Heart Disease Present

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/your-username/Medical_Disease_Prediction.git
```

### Move to Project Directory

```bash
cd Medical_Disease_Prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Model Training

```bash
python train.py
```

This will:

* Train the machine learning model
* Evaluate model performance
* Save:

  * disease_model.pkl
  * scaler.pkl

inside the models folder.

---

## 🌐 Run Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal:

```text
http://localhost:8501
```

---

## 📈 Model Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Selection
5. Train-Test Split
6. Feature Scaling
7. Model Training
8. Model Evaluation
9. Model Saving
10. Real-Time Prediction

---

## 📊 Performance Metrics

The models are evaluated using:

* Accuracy Score
* Classification Report
* Confusion Matrix

The Random Forest Classifier achieved the best performance and was selected as the final model.

---

## 🖼️ Application Screenshots

### Home Page

<h3>Result Page</h3>
<img src="screenshots/result.png" width="800">

### Input Prediction Page

<h3>Prediction Page</h3>
<img src="screenshots/prediction.png" width="800">

### Prediction Result



---

<h3>Home Page</h3>
<img src="screenshots/home.png" width="800">

<h3>Prediction Page</h3>
<img src="screenshots/prediction.png" width="800">



## 🔮 Future Enhancements

* PDF Medical Report Generation
* User Authentication System
* Cloud Deployment
* Disease Recommendation Engine
* AI Chatbot Integration
* Multi-Disease Prediction Support

---

## 🎯 Resume Highlights

* Developed an end-to-end Medical Disease Prediction System using Python and Scikit-Learn.
* Performed data preprocessing, feature engineering, exploratory data analysis, and model evaluation.
* Compared multiple machine learning algorithms to identify the best-performing model.
* Built an interactive Streamlit dashboard for real-time disease prediction.
* Implemented model persistence using Joblib for deployment readiness.

---

## 👩‍💻 Author

Narayanavanam Deepika

B.Tech – Artificial Intelligence & Data Science

Mother Theresa Institute of Engineering and Technology

GitHub: https://github.com/deepikanarayanavanam


