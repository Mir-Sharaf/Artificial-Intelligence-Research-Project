# Artificial Intelligence Research Project

## Project 2: Abalone Sex Classification

INFO40975 Artificial Intelligence final research project, implemented in Google Colab using PyCaret 4.0.0a8.

## Abstract

This project investigates the classification of abalones into female, infant, and male categories using the UCI Abalone dataset. The dataset contains 4,177 records, with eight numerical features used to predict the Sex category. A stratified 70/30 training and test split was applied, and 18 available classifiers were compared using 10-fold stratified cross-validation. Standardization was fitted within each training fold through model pipelines. Accuracy was selected as the ranking metric because the target categories were reasonably balanced. The multilayer perceptron (MLP) achieved the highest initial cross-validation accuracy of 55.80%. Randomized tuning of five parameter combinations increased this to 56.42%. The selected model achieved 56.54% accuracy, 0.7656 AUC, and 0.5379 weighted F1 on 1,254 reserved test records. Infants were identified most successfully, while females were frequently misclassified as males. The fitted pipeline and label encoder were saved and reloaded, reproducing all original test predictions.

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

The notebook downloads the source data directly. A separate dataset upload is unnecessary.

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

All eight input features are retained. The inspection found no missing values or duplicate records. Target categories are label-encoded. There are 1,307 females, 1,342 infants, and 1,528 males.

## Method

- Stratified split: 2,923 training records and 1,254 test records.
- Ten-fold stratified cross-validation on the training set, with random seed 42.
- A version-specific `ScaledClassificationExperiment` adds a `StandardScaler` and classifier pipeline for each registered model. PyCaret normalization is disabled so scaling is learned inside each cross-validation training fold.
- All 18 classifiers available in the recorded environment are compared by accuracy.
- Precision, recall, F1, AUC, Kappa, and MCC provide additional performance information. The reported aggregate precision, recall, and F1 are weighted averages; the classification report also includes macro averages.
- Five MLP parameter combinations are evaluated by randomized search. The selected model is determined using cross-validation accuracy before test evaluation.

## Results

| Model stage | Cross-validation accuracy |
|---|---:|
| Original MLP | 55.80% |
| Tuned MLP | 56.42% |

| Test metric | Tuned MLP |
|---|---:|
| Accuracy | 0.5654 |
| AUC | 0.7656 |
| Weighted recall | 0.5654 |
| Weighted precision | 0.5542 |
| Weighted F1 | 0.5379 |
| Kappa | 0.3409 |
| MCC | 0.3530 |

Best settings among the five combinations tested: `hidden_layer_sizes=(50,)`, `activation="relu"`, `alpha=0.01`, and `learning_rate_init=0.01`.

The model correctly classified 709 of 1,254 test records. Infant recall was 83.13%, female recall was 22.96%, and male recall was 61.87%. The most frequent error was predicting females as males (246 records). The small tuning search and uneven performance across categories are limitations. These results apply to this split and recorded environment.

## Running the notebook

1. Download the notebook or open its GitHub URL from [Google Colab](https://colab.research.google.com/).
2. Run its installation cell for `pycaret==4.0.0a8`.
3. Ensure `matplotlib`, `xgboost`, and `lightgbm` are installed to support the plots and optional classifiers used in the recorded run. If needed, install them in a separate setup cell with `%pip install matplotlib xgboost lightgbm`, then restart the runtime if requested.
4. Run the notebook from top to bottom. Model comparison can take several minutes.
5. Confirm that Part 6 reports `Restored predictions match: True`.
6. Download both generated files from the `artifacts` folder before the Colab runtime ends.

For a local Python environment, install dependencies with `python -m pip install -r requirements.txt`, then open the notebook in Jupyter.

The recorded run used Python 3.13.18, PyCaret 4.0.0a8, scikit-learn 1.6.1, pandas 2.2.3, NumPy 2.4.6, SciPy 1.16.3, and joblib 1.6.0. These observed versions are recorded in `requirements.txt`. Versions of matplotlib, XGBoost, and LightGBM were not captured in the uploaded notebook, so their requirements remain unpinned. This is a partial environment specification, and dependency changes may affect availability or results. The custom experiment class uses a PyCaret internal method and is intended for the pinned PyCaret release.

The saved outputs were reviewed; this repository preparation did not rerun model training or test a fresh dependency installation.

## Generated model files

Running Part 6 creates:

- `artifacts/abalone_classifier.pkl`: fitted preprocessing and classifier pipeline.
- `artifacts/abalone_label_encoder.pkl`: mapping between encoded predictions and F, I, M.

These files are generated by the notebook and are not included in this repository package.

## Acknowledgements

- [UCI Machine Learning Repository: Abalone](https://archive.ics.uci.edu/dataset/1/abalone)
- [PyCaret classification notebook template](https://github.com/pycaret/pycaret/blob/main/notebooks/01_classification.ipynb)
- [scikit-learn](https://scikit-learn.org/)

## Licence

Project code and documentation are provided under the [MIT License](LICENSE). The dataset and third-party dependencies retain their respective licences.
