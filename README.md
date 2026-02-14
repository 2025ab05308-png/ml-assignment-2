# ML Assignment 2 - Classification Models Deployment

## Problem Statement
This project implements multiple classification models on the Breast Cancer dataset and deploys them using Streamlit.

---

## Dataset Description
Dataset: Breast Cancer Wisconsin Dataset  
Instances: 569  
Features: 30  
Target Classes:
- 0 = Malignant
- 1 = Benign

---

## Models Used and Evaluation Metrics

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|------|----------|-----|----------|--------|----|-----|
| Logistic Regression |  |  |  |  |  |  |
| Decision Tree |  |  |  |  |  |  |
| KNN |  |  |  |  |  |  |
| Naive Bayes |  |  |  |  |  |  |
| Random Forest |  |  |  |  |  |  |
| XGBoost |  |  |  |  |  |  |

---

## Observations

| Model | Observation |
|------|-------------|
| Logistic Regression | High accuracy and stable performance |
| Decision Tree | Simple but may overfit |
| KNN | Works well but depends on neighbor choice |
| Naive Bayes | Fast baseline with decent results |
| Random Forest | Strong ensemble performance |
| XGBoost | Best overall model with high AUC |

---

## Streamlit App Features
- Upload CSV Dataset  
- Model Selection Dropdown  
- Metrics Display  
- Confusion Matrix + Classification Report  
## Models Used and Evaluation Metrics

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|------|----------|-----|----------|--------|----------|------|
| Logistic Regression | 0.9561 | 0.9977 | 0.9459 | 0.9859 | 0.9655 | 0.9068 |
| Decision Tree | 0.9386 | 0.9324 | 0.9444 | 0.9577 | 0.9510 | 0.8689 |
| KNN | 0.9561 | 0.9959 | 0.9342 | 1.0000 | 0.9660 | 0.9086 |
| Naive Bayes | 0.9737 | 0.9984 | 0.9595 | 1.0000 | 0.9793 | 0.9447 |
| Random Forest (Ensemble) | 0.9649 | 0.9949 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |
| XGBoost (Ensemble) | 0.9561 | 0.9908 | 0.9583 | 0.9718 | 0.9650 | 0.9064 |


## Observations on Model Performance

| Model | Observation |
|------|-------------|
| Logistic Regression | Performed very well with high AUC and balanced precision-recall, making it a strong baseline model. |
| Decision Tree | Slightly lower accuracy and MCC, indicating possible overfitting compared to ensemble methods. |
| KNN | Achieved perfect recall (1.0), meaning it detected all positive cases, but precision was slightly lower. |
| Naive Bayes | Best overall performance with highest accuracy, AUC, F1 score, and MCC, showing excellent classification ability. |
| Random Forest (Ensemble) | Strong ensemble performance with high accuracy and stability, slightly below Naive Bayes. |
| XGBoost (Ensemble) | Good results but slightly lower AUC compared to other models, still a reliable ensemble method. |
