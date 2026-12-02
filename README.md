# Detecting-Hardware-Trojans-Final-Project
EE 462/562 Final Project. Hardware Trojan detection using LightGBM and PCA with Gaussian Naive Bayes. This project builds on Kkalais’s Hardware-Trojan-Detection repository and uses its dataset and original Python files.


Hardware Trojan Detection Using PCA with Gaussian Naive Bayes and LightGBM
Project Overview
Hardware Trojans are intentional modifications to a circuit that can alter its behavior, leak sensitive information, or disrupt operation. This project evaluates whether machine learning models can distinguish Trojan-infected circuits from Trojan-free circuits using area and power features.

We implemented and compared two approaches: principal component analysis (PCA) followed by Gaussian Naive Bayes, and LightGBM. Both use the circuit dataset and Python preprocessing code provided by Konstantinos Kalais [1]. We evaluated the models using accuracy, macro F1 score, and training time.
Repository Contents
File	Description
preprocess.py	Prepares the circuit data for classification using preprocessing code from Kalais [1].
implementedcode.py	Runs both classification models and prints their evaluation results.
HEROdata2.xlsx	Contains the features Kalais extracted from Trust-Hub benchmark circuits [1].


Installation and Setup
We ran the project in Spyder using Python 3.11.
1. Download preprocess.py, implementedcode.py, and HEROdata2.xlsx and place them in the same folder.
2. Open a terminal in the Python environment that Spyder uses and install the required packages.
   python -m pip install pandas scikit-learn numpy lightgbm openpyxl
Running the Code
1. Open implementedcode.py in Spyder.
2. Set Spyder’s working directory to the folder containing the three project files.
3. Click Run file or press F5. The results for both models will appear in the Spyder console.
References
[1] Konstantinos Kalais. Machine Learning Techniques for Hardware Trojan Detection. Source of the circuit dataset and original Python preprocessing code.
Authors
- Jorge Hernandez Jr.
- Josue Olivos
