# Network Traffic Anomaly Detection Using Machine Learning

A machine learning-based network traffic analysis system designed to detect anomalous network activity using the XGBoost algorithm.

This project was developed as a bachelor's diploma project at the International Information Technology University (IITU), Kazakhstan.

## Project Overview

The project focuses on developing and evaluating a machine learning-based anomaly detection system for network traffic analysis.

Traditional signature-based intrusion detection systems may struggle to identify previously unseen attack patterns. To address this challenge, the project applies machine learning techniques to distinguish normal network traffic from anomalous activity.

The proposed solution combines network traffic preprocessing, feature selection, machine learning model evaluation, and a Flask-based web application.

## Objectives

- Analyze network traffic characteristics and common attack types.
- Preprocess the NSL-KDD dataset.
- Select relevant features for model training.
- Train and compare machine learning models.
- Integrate the selected model into a web application.
- Evaluate the system's performance and usability.

## Methodology

The project follows several main stages:

1. **Dataset preparation:** The NSL-KDD dataset is used for training and testing.
2. **Data preprocessing:** Network traffic records are prepared for binary classification.
3. **Feature selection:** The 10 most relevant features are selected from the dataset.
4. **Model development:** Machine learning models are trained and evaluated.
5. **Model selection:** XGBoost is selected as the final detection model.
6. **System integration:** The selected model is integrated into a Flask-based web application.

## Model Performance

| Metric | Result |
|---|---:|
| Selected model | XGBoost |
| Dataset | NSL-KDD |
| Selected features | 10 |
| Classification task | Binary classification |
| Accuracy | 88.61% |

*Note: The accuracy value is reported in the diploma project presentation. Additional evaluation metrics can be added when the corresponding experimental results are available.*

## System Architecture

The system consists of the following components:

- **NSL-KDD Dataset:** Provides network traffic records for model training and testing.
- **Data Processing:** Handles preprocessing, encoding, scaling, and feature selection.
- **Machine Learning Model:** Uses XGBoost to classify network traffic.
- **Prediction Engine:** Processes input data and generates detection results.
- **Web Application:** Provides an interface for interacting with the detection system.

## Application Features

The web application supports:

- Manual network traffic analysis.
- Batch traffic analysis.
- Live network traffic monitoring.
- Normal and anomalous traffic classification.
- Visual presentation of prediction results.
- Confidence scores and contributing feature information.

## Technology Stack

- **Programming Language:** Python
- **Machine Learning:** XGBoost
- **Web Framework:** Flask
- **Frontend:** HTML, CSS
- **Dataset:** NSL-KDD

## Project Screenshots

### System Architecture

![System Architecture](results/system_architecture.png)

### Web Application Interface

![Application Interface](results/application_interface.png)

### Model Performance

![Model Performance](results/model_performance.png)

*Replace the image paths above with the actual names of the uploaded files.*

## Team Contributions

This project was developed by a team of three students.

My contribution — **Backend Development**:
- Developed the Flask backend.
- Worked on system integration.
- Contributed to application deployment.

Other project responsibilities:
- **UI/Frontend Development:** Web design, visualization, and user interface development.
- **Machine Learning Engineering:** Feature engineering, model training, and anomaly detection research.

## Academic Information

**Project Title:** Development of an AI Model for Network Traffic Analysis (Anomaly Detection)

**Degree Program:** 6B06303 — Network Security

**University:** International Information Technology University (IITU), Kazakhstan

**Project Type:** Bachelor's Diploma Project

**Year:** 2026

## Future Improvements

- Adaptation of the system to real corporate network traffic.
- Extension from binary classification to multi-class attack classification.
- Deployment optimization for cloud and large-scale environments.

## Disclaimer

This project was developed for academic and research purposes. Its reported performance is based on experiments with the NSL-KDD dataset and should not be interpreted as a guarantee of effectiveness in real-world production networks.
