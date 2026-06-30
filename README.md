# Mushroom Classification System using Machine Learning

**Organization:** CodTech IT Solutions  
**Name:** Gracy Sweety T  
**Intern ID:** CITS4640
**Domain:** Machine Learning  
**Duration:** 14 June 2026 – 26 July 2026

---

## Project Overview
This repository contains an end-to-end Machine Learning pipeline developed during my internship at CodTech IT Solutions. The project aims to classify mushrooms as either **edible** or **poisonous** based on their physical characteristics using predictive modeling.

## Technical Stack
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn (Decision Tree, Random Forest, Logistic Regression)

## Workflow & Methodology
1. **Data Preprocessing:** Handled hidden missing values, cleaned the dataset, and performed Label Encoding to convert categorical data into numerical format.
2. **Exploratory Data Analysis (EDA):** Generated correlation heatmaps to identify primary features affecting toxicity.
3. **Model Training:** Designed and trained multiple classification algorithms to compare performance.
4. **Evaluation:** Validated the models using advanced metrics, including Confusion Matrices and ROC-AUC curves.
5. **Deployment Preparation:** Serialized the highest-performing model into a `.pkl` file for real-world inference.

## Key Results
* The **Random Forest Classifier** emerged as the optimal model.
* Achieved **100% Accuracy** on the testing dataset.
* Demonstrated maximum precision and recall, ensuring safety-critical reliability in identifying poisonous mushrooms.

## Repository Structure
* `data/`: Contains the raw dataset.
* `notebooks/`: Jupyter notebooks detailing the EDA, preprocessing, and training steps.
* `models/`: Contains the saved `mushroom_classifier.pkl` model.
* `outputs/`: Evaluation graphs (Confusion Matrix, ROC Curve).
