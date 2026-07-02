# Fetal Health Prediction

## Overview

Fetal Health Prediction is an AI-powered application that assists in the early detection of fetal abnormalities using ultrasound images and clinical data. The project combines deep learning and machine learning models to classify fetal health conditions and support healthcare professionals in making informed decisions.

## Features

- Prediction using ultrasound images
- Clinical data-based health prediction
- Interactive Streamlit web application
- Deep learning model for image classification
- XGBoost model for tabular data analysis
- Fast and user-friendly interface

## Technologies Used

- Python
- Streamlit
- TensorFlow / Keras
- XGBoost
- Scikit-learn
- NumPy
- Pandas
- Pillow

## Project Structure

```
Fetal-Health/
│── app.py
│── binary_abnormality_model.h5
│── xgboost_tabular_model.pkl
│── requirements.txt
│── README.md
```

## Models Used

- **CNN (TensorFlow/Keras)** for ultrasound image classification.
- **XGBoost** for prediction using tabular clinical features.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/your-username/Fetal-Health.git
```

2. Navigate to the project directory:

```bash
cd Fetal-Health
```

3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

