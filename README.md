# MLOps Assignment 1 
Iris Classification with MLflow Monitoring

1. Problem Statement
The goal of this project is to classify Iris flower species
(Setosa, Versicolor, Virginica) using machine learning models 
and monitor their performance using MLflow. The project 
demonstrates model comparison, logging, and registration.

2. Dataset Description
Dataset: Iris dataset from sklearn.datasets
Samples: 150
Features: 4 (Sepal Length, Sepal Width, Petal Length, Petal Width)
Classes: 3 (Setosa, Versicolor, Virginica)

3.Model Registration 
The best model (Random Forest) is registered in MLflow Model Registry.
Registered Model Name: Iris_RandomForest
Version: 1
Stage: Production

Comparison table:
Model	Accuracy	Precision	Recall	F1 Score
Logistic Regression	1.0	1.0	1.0	1.0
Random Forest	1.0	1.0	1.0	1.0
Support Vector Machine	1.0	1.0	1.0	1.0

Notes for README:
Since all models achieved perfect scores, any of them could be considered the best.
Random Forest is selected for registration because it generally handles non-linear decision boundaries better and is robust for production use.

ScreenShots
<img width="1167" height="614" alt="svm" src="https://github.com/user-attachments/assets/ed462545-4500-40a1-9803-05751442e3a1" />
<img width="1146" height="590" alt="runs" src="https://github.com/user-attachments/assets/9685654e-2099-47eb-8af7-3558bd0e6eaa" />
<img width="760" height="315" alt="modle_results" src="https://github.com/user-attachments/assets/4ecc6ffc-7790-4f9c-b24e-64394c019e16" />
<img width="1361" height="693" alt="mlflow" src="https://github.com/user-attachments/assets/fc496871-0bdf-4711-a39f-739b824a0d27" />
<img width="1151" height="650" alt="lr" src="https://github.com/user-attachments/assets/fa011bf6-3051-4537-bdbb-2e8d85193690" />

<img width="1117" height="620" alt="randmf" src="https://github.com/user-attachments/assets/1a11255f-53db-4719-bee1-acc3ae4d2cda" />

