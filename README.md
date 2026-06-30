# Digit Recognizer Solution

This repository contains a simple and effective machine learning solution for the [Kaggle Digit Recognizer competition](https://www.kaggle.com/c/digit-recognizer), the "Hello World" of computer vision. 

The goal of this competition is to correctly identify digits from a dataset of tens of thousands of handwritten images (the MNIST dataset).

## Submission File Description

The competition evaluates submissions based on **Categorization Accuracy** (the percentage of images you predict correctly).

The expected format for the submission is a CSV file containing two columns:
- `ImageId`: The index of the image in the test set (starting from 1).
- `Label`: The predicted digit for that image (an integer from 0 to 9).

Example:
```csv
ImageId,Label
1,2
2,0
3,9
etc.
```

## Solution Overview

The current solution uses a **Random Forest Classifier** built with Python and `scikit-learn`. 

The `solve_digit_recognizer.py` script performs the following:
1. **Loads Data**: Reads `train.csv` and `test.csv`.
2. **Preprocesses**: Normalizes pixel values (ranging from 0-255) to a scale of `0.0` to `1.0`.
3. **Trains Model**: Splits the data (90% training, 10% validation) and trains a Random Forest model with 100 decision trees (`n_estimators=100`).
4. **Evaluates**: Computes and logs the accuracy on the validation split. 
5. **Generates Submission**: Predicts the labels for the test dataset and outputs them in the exact format expected by Kaggle (`submission.csv`).

## Requirements

Ensure you have Python installed along with the following packages:
- `pandas`
- `numpy`
- `scikit-learn`

You can install these dependencies using `pip`:
```bash
pip install pandas numpy scikit-learn
```

## Usage

To train the model and generate the predictions, simply run the Python script:

```bash
python solve_digit_recognizer.py
```

After the script finishes (usually in under a minute), a file named `submission.csv` will be created in the directory. You can directly upload this file to Kaggle to get your score.
