# Smoke Detection Sensor Fusion

## Summary

This repository analyzes a smoke-detection dataset collected from a multi-sensor embedded system. The objective is to understand the sensor data, build an interpretable modeling workflow, and evaluate the selected model with attention to safety-critical misclassification.

The strongest model family is `RandomForestClassifier`. In the modeling notebook, it outperforms the linear baselines and the single decision tree across both validation views:

- Stratified holdout validation recall: `0.999888`
- 10-fold stratified cross-validation recall: `0.999888`
- Tuned Random Forest test recall: `0.999777`
- Tuned Random Forest test precision: `1.000000`
- Tuned Random Forest test false negatives: `2`
- Tuned Random Forest test false positives: `0`

For smoke detection, these results are promising but not deployment proof. False negatives are the highest-risk error because they represent missed smoke alarms. The error-analysis notebook therefore focuses on threshold behavior and direct inspection of the remaining false negatives.

## Data Source And Context

The dataset comes from Stefan Blattmann's Hackster project, **Real-time Smoke Detection with AI-based Sensor Fusion**:

https://www.hackster.io/stefanblattmann/real-time-smoke-detection-with-ai-based-sensor-fusion-1086e6

The original project explores smoke detection using sensor fusion on embedded hardware. The sensor set includes gas, particulate matter, temperature, humidity, and pressure measurements.

Important context:

- The system is a DIY/additional safety project, not a certified smoke-detector replacement.
- The source project describes data collection across multiple conditions, including indoor/outdoor normal conditions, fire training scenarios, grills, and high-humidity settings.
- The dataset used here contains `62,630` rows and `15` columns.
- The target variable is `Fire_Alarm`.
- `UTC` and `CNT` are treated as metadata, not deployable sensor evidence.

## Safety And Misclassification Context

Smoke and fire detection is a safety-critical classification problem. A false negative means smoke or fire is present but the model does not raise an alarm. This can delay evacuation and may contribute to property damage, injury, or loss of life.

False positives are also undesirable because they can create unnecessary disruption, panic, or alarm fatigue. However, in this use case they are usually less severe than missed alarms.

Because of this cost asymmetry, model evaluation prioritizes:

- Recall for the alarm class
- False negative count
- False negative rate
- Precision-recall AUC
- Confusion matrix review

Accuracy is reported, but it is not sufficient on its own.

## Feature Definition

The modeling workflow uses a compact feature set based on physical sensor readings.

Selected features:

```text
Temperature[C]
Humidity[]
TVOC[ppb]
eCO2[ppm]
Raw_H2
Raw_Ethanol
Pressure[hPa]
PM1.0
NC0.5
```

Excluded columns:

```text
UTC   - timestamp metadata, not a physical smoke measurement
CNT   - sample counter, likely to encode collection sequence
PM2.5 - redundant with other particle measurements in this dataset
NC1.0 - redundant with other particle measurements in this dataset
NC2.5 - redundant with other particle measurements in this dataset
```

The feature decision is intentionally conservative. The goal is to keep the baseline understandable and reduce reliance on metadata or highly redundant particle measurements.

## Methodology

The project is organized into three notebooks.

### 1. Exploratory Data Analysis

Notebook:

```text
notebooks/eda_smoke_detection.ipynb
```

Purpose:

- Inspect data quality and target balance.
- Interpret sensor distributions by alarm state.
- Review correlations with `Fire_Alarm`.
- Review intercorrelation among sensor fields.
- Avoid unnecessary plots that do not support a modeling or interpretation decision.

### 2. Modeling And Validation

Notebook:

```text
notebooks/modeling_smoke_detection.ipynb
```

The modeling notebook compares four model families:

```text
LogisticRegression
LinearSVC
DecisionTreeClassifier
RandomForestClassifier
```

Validation design:

- Run 1: stratified holdout split with `60%` train, `20%` validation, `20%` test.
- Run 2: 10-fold stratified K-fold cross-validation on the development set.
- Random state: `1000`.
- The test split is kept untouched until final evaluation.

The selected model family is Random Forest. A small grid search is then applied only to the selected model family.

Best tuned parameters:

```python
{
    "class_weight": "balanced",
    "max_depth": None,
    "max_features": "sqrt",
    "min_samples_leaf": 5,
    "n_estimators": 200,
}
```

Best grid-search cross-validation recall:

```text
0.999916
```

Final tuned Random Forest test performance:

```text
accuracy:  0.999840
precision: 1.000000
recall:    0.999777
f1:        0.999888
roc_auc:   1.000000
pr_auc:    1.000000
```

Final test confusion matrix:

```text
            predicted_0  predicted_1
actual_0          3574            0
actual_1             2         8950
```

### 3. Error Analysis

Notebook:

```text
notebooks/error_analysis_smoke_detection.ipynb
```

The error-analysis notebook does not perform new model selection. It uses the tuned Random Forest configuration from the modeling notebook.

Workflow:

- Recreate the same stratified split.
- Train the tuned Random Forest on the training split for validation threshold review.
- Keep the default threshold if validation recall already meets the target.
- Train the tuned Random Forest on the development set.
- Evaluate once on the untouched test split.
- Inspect false negatives and false positives directly.

Validation threshold result:

```text
Default validation recall: 0.999777
Selected threshold:       0.5000
```

Test error-analysis result:

```text
false negatives: 2
false positives: 0
```

The two false negatives had predicted probabilities below the default threshold:

```text
0.139531
0.466163
```

This matters because even a very strong aggregate score still leaves missed alarm cases that require review.

## Key Findings

### Random Forest Is The Best Candidate In This Workflow

Random Forest has the strongest balance of recall, precision, F1, ROC AUC, and PR AUC across the validation workflow. It is also a better fit than a single decision tree because it reduces the instability of relying on one tree structure.

### Linear Models Are Useful Baselines But Miss More Alarm Cases

`LogisticRegression` and `LinearSVC` provide useful reference points. They show that the selected sensor features carry strong signal, but their recall and precision-recall behavior trail the Random Forest.

### Very High Accuracy Does Not Remove The Need For Error Analysis

The tuned Random Forest test accuracy is close to 1, but the confusion matrix still shows `2` false negatives. In smoke detection, these two cases matter more than the aggregate accuracy suggests.

### The Default Threshold Is Defensible For This Dataset

The validation threshold review keeps the default `0.50` threshold because validation recall already meets the target. Lowering the threshold can be considered in future work, but the current validation evidence does not require it.

## Limitations And Uncertainty

The results should be interpreted as a dataset-level modeling study, not as proof of deployment readiness.

Main limitations:

- The dataset does not provide rich scenario labels for controlled scenario-aware validation.
- Sensor readings collected close together may be more similar than truly independent future observations.
- The model has not been validated on an external dataset from a different device, building, environment, or smoke source.
- Threshold choice should be revisited under real operating costs and acceptable false-alarm rates.
- The source project is not a certified smoke detector system, so this analysis should not be framed as a replacement for certified safety equipment.

## Repository Structure

```text
data/
  raw/
    smoke_detection.arff
  processed/
    smoke_detection_with_time.csv
notebooks/
  eda_smoke_detection.ipynb
  modeling_smoke_detection.ipynb
  error_analysis_smoke_detection.ipynb
src/
  smoke_detection/
    config.py
    data.py
requirements.txt
README.md
```

## Reproducibility

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run notebooks in this order:

```text
notebooks/eda_smoke_detection.ipynb
notebooks/modeling_smoke_detection.ipynb
notebooks/error_analysis_smoke_detection.ipynb
```

The notebooks are designed to run from the project root or from inside the `notebooks/` directory.

## Recommended Next Steps

The next improvements should focus on validation quality rather than adding more complex models immediately:

- Add true scenario-aware validation if scenario metadata becomes available.
- Test the selected model on external data from a different collection environment.
- Review the two false negatives with domain context.
- Tune the operating threshold only after defining an acceptable false-positive rate.
- Consider gradient boosting models after the current Random Forest baseline is fully reviewed.
