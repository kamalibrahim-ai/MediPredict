# MediPredict - Diabetes Prediction System

## Overview
MediPredict is an educational diabetes prediction project currently under development. This repository currently includes the data exploration and preprocessing components.

## Dataset
- Dataset: Pima Indians Diabetes Dataset
- Source: https://huggingface.co/datasets/khoaguin/pima-indians-diabetes-database
- License declared by the dataset publisher: Apache-2.0
- Number of records: 768
- Features: 8
- Target: y

## Preprocessing
- Invalid zero values handling
- Missing values imputation using median
- Train / Validation / Test splitting
- Feature scaling using StandardScaler
- Class balancing using SMOTE

## Project Structure
- data/: Original dataset
- preprocessing/: Data preprocessing code
- preprocessing/saved/: Saved preprocessing objects and processed data
- explore_data.py: Initial data exploration

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn

## Disclaimer
This is an educational project and is not intended for medical diagnosis.

