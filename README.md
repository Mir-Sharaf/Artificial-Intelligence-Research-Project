# Artificial Intelligence Research Project

## Project 2: Abalone Sex Classification

INFO40975 Artificial Intelligence final research project, implemented in Google Colab using PyCaret 4.0.0a8.

## Abstract

This project investigates how machine learning can classify abalones into female, infant, and male categories using physical measurements and ring count. Eighteen classification models were compared using PyCaret on the UCI Abalone dataset, which contains 4,177 records and eight numerical input features. Models were ranked by accuracy using ten-fold stratified cross-validation on the training data. The multilayer perceptron achieved the highest initial cross-validation accuracy, which increased from 55.80% to 56.69% after hyperparameter tuning. On the reserved test set, the tuned model achieved 57.58% accuracy, an AUC of 0.7636, and a weighted F1 score of 0.5666. The model performed best when identifying infants, while females were frequently misclassified as males. These findings show that the selected features support some discrimination between categories, although distinguishing females from males remains a limitation.

## Video presentation

**Pending:** Add the public YouTube or Loom link after recording the five-minute presentation. Replace this notice before final submission.

## Notebook

[View the completed notebook](Project_2_Abalone_Classification.ipynb)

The notebook contains saved outputs for all seven sections:

1. Dataset Loading and Inspection
2. Preprocessing and Experiment Setup
3. Classification Model Comparison
4. Hyperparameter Tuning
5. Test-Set Evaluation
6. Persist the Fitted Pipeline
7. Inspect the Experiment Event Log

## Dataset and features

Source: [UCI Abalone dataset](https://archive.ics.uci.edu/dataset/1/abalone).

| Column | Type | Role |
|---|---|---|
| Sex | Categorical: F, I, M | Target |
| Length | Numerical | Input |
| Diameter | Numerical | Input |
| Height | Numerical | Input |
| Whole_weight | Numerical | Input |
| Shucked_weight | Numerical | Input |
| Viscera_weight | Numerical | Input |
| Shell_weight | Numerical | Input |
| Rings | Numerical | Input |

All eight input features were retained. The inspection found no missing values or duplicate records. Target categories are label-encoded. There are 1,307 females, 1,342 infants, and 1,528 males.

## Method

- Stratified 70/30 training and test split, with random seed 42.
- Ten-fold stratified cross-validation, with standardization fitted within each training fold.
- Comparison of 18 classifiers ranked by accuracy, followed by tuning and test-set evaluation of the selected MLP.

## Results

| Model stage | Cross-validation accuracy |
|---|---:|
| Original MLP | 55.80% |
| Tuned MLP | 56.69% |

| Test metric | Tuned MLP |
|---|---:|
| Accuracy | 57.58% |
| AUC | 0.7636 |
| Weighted recall | 0.5758 |
| Weighted precision | 0.5721 |
| Weighted F1 | 0.5666 |
| Kappa | 0.3574 |
| MCC | 0.3625 |

Best settings among the 30 combinations tested:
`hidden_layer_sizes=(50, 50)`, `activation="tanh"`,
`alpha=0.01`, and `learning_rate_init=0.001`.

The model correctly classified 722 of 1,254 test records.
Recall was 77.67% for infants, 60.78% for males, and 33.16%
for females. The most frequent error was predicting females
as males, affecting 227 records.

The notebook includes a confusion matrix with counts and percentages, and a bar chart comparing precision, recall, and F1 across categories. Distinguishing females from males remains a limitation.

## Interactive Demo
https://huggingface.co/spaces/MirSharaf25/Abalone-Classifier

The Hugging Face application lets users enter eight measurements
or select an example to obtain a predicted category and probability
scores.

The trained model's preprocessing values, neural network weights,
and category mapping were exported from the saved PKL files into
`model.json`. The webpage loads these parameters and calculates
predictions directly in the browser.

## Acknowledgements

- [UCI Machine Learning Repository: Abalone](https://archive.ics.uci.edu/dataset/1/abalone)
- [PyCaret classification notebook template](https://github.com/pycaret/pycaret/blob/main/notebooks/01_classification.ipynb)

## Licence

Project code and documentation are provided under the [MIT License](LICENSE). The dataset and third-party dependencies retain their respective licences.
