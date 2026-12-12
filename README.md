
# Student Academic Performance Prediction and Early Support Recommendation System

**Student:** Muhammad Faisal  
**Registration No:** 17016  
**University:** CUSIT Peshawar  
**Course:** Programming for Artificial Intelligence  
**Project Type:** Individual

## Project Overview

A machine learning-based educational support prototype that predicts student academic outcomes and suggests supportive interventions.

## Datasets

Official UCI Student Performance Dataset:

https://archive.ics.uci.edu/dataset/320/student+performance

- Mathematics: student-mat.csv
- Portuguese: student-por.csv

Mathematics is used for model training and prediction. Portuguese is used for dataset analysis and comparison.

## Target

- Pass: G3 >= 10
- At Risk: G3 < 10

## Input Features

studytime, failures, schoolsup, famsup, paid, activities, higher, internet, traveltime, absences, health, freetime, goout.

## Models

1. Logistic Regression
2. Random Forest
3. Balanced Logistic Regression

Model selection prioritises At Risk recall, followed by At Risk F1.

## Web Application

The Streamlit application includes:

- Dataset dashboard
- Dataset comparison and visualizations
- Model performance
- Confusion matrix
- Student prediction form
- Early support recommendations

## Run Locally

Install packages:

pip install -r requirements.txt

Start application:

streamlit run app.py

## Live Deployment

Deploy this public GitHub repository using Streamlit Community Cloud:

https://share.streamlit.io/

Main file: app.py

## Limitations and Responsible Use

The dataset contains historical records from two Portuguese secondary schools, not CUSIT students. Predictions are estimates and require teacher review. Local validation is necessary before any real-world use.

This application must not be used for punishment, grading, admission, or other high-stakes decisions.

## Dataset Reference

Cortez, P. (2008). Student Performance. UCI Machine Learning Repository.

https://doi.org/10.24432/C5TG7T
