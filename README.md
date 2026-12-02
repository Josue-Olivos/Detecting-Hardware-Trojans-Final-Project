# Hardware Trojan Detection using PCA with Gaussian Naive Bayes & LightGBM

## Project Overview
Hardware Trojans are intential circuit modifications that can corrupt results, leak information, or interrupt operation. This a problem today that requires the detection of Hardware Trojans to prevent these modifications

This project uses the provided Python code that preprocesses data that is also provided from Kalais [1]. This preprocessed data is then used to implement the two algorithms, PCA with Gaussian Naive Bayes and LightGBM in our project.
## Installation and setup instructions
Spyder with Python version 3.11 will need to be installed to run the code. Additionally, libraries pandas, numpy, sklearn, openpyxl, and lightgbm will be needed. To install them, enter in console the following command:
```
pip3 install pandas scikit-learn numpy lightgbm openpyxl

```
You will also need to download the codes with the excel file that contains the data

``` 
preprocess.py
```

``` 
implementedcode.py
``` 

``` 
HEROdata2.xlsx
``` 

Put these files under one folder so that the code can run without errors.

## How to run the code

Open Spyder IDE and open implementedcode.py. Click the green triangle that says run file or press F5 to run the file. This will then show the results in the console.

## Required Dependencies
``` 
Spyder IDE with Python Version 3.11
Libraries: pandas, scikit-learn, numpy, lightgbm, and openpyxl
Files preprocess.py, implementedcode.py, and HEROdata2.xlsx
``` 

## Repository Contents
**preprocess.py** - contains the code to run the preprocessed data provided by Kalais [1]

**implementedcode.py** - contains the code to run the two implemented machine learning algorithms for Hardware Trojan detection, PCA with Gaussian Naive Bayes and LightGBM. Additionally, results are also printed out.

**HEROdata2.xlsx** - contains the data obtained by Kalais [1] from extracting features of circuits from Trust-Hub.

## References

* [1] **Machine Learning Techniques for Hardware Trojan Detection** by Konstantinos Kalais – Used for data preprocessing. ([Repository Link](https://github.com/Kkalais/Hardware-Trojan-Detection/tree/master?tab=readme-ov-file))

## Authors
Jorge Hernandez Jr

Josue Olivos
