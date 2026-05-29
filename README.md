# Heart Failure Mortality Prediction

This repository contains a machine learning project dedicated to predicting the mortality of patients with heart failure using clinical records. The project uses a clinical dataset consisting of 299 patient records and implements two distinct classification approaches: a **Support Vector Classifier (SVC)** and a **deep Artificial Neural Network (ANN)** built with Keras.

---

## Project Structure

- `heart_failure_clinical_records_dataset.csv`: Tabular dataset containing 299 clinical records of heart failure patients.
- `heart_failure_prediction.ipynb`: Jupyter notebook containing the complete pipeline: data exploration, visualization, standard scaling, model construction, training, validation, and performance evaluation.

---

## Dataset Description

The dataset features 13 clinical attributes, including 12 predictive features and 1 binary classification target. 

| Feature Name | Description | Value Type / Units | Physiological Context |
| :--- | :--- | :--- | :--- |
| `age` | Patient age | Years (float/int) | Risk of cardiovascular disease increases with advanced age. |
| `anaemia` | Decrease of red blood cells or hemoglobin | Binary (0 = Absent, 1 = Present) | Anaemia can exacerbate heart failure by increasing cardiac workload. |
| `creatinine_phosphokinase` | Blood level of the CPK enzyme | mcg/L (integer) | Elevated CPK can indicate damage to the myocardium or other muscles. |
| `diabetes` | History of diabetes mellitus | Binary (0 = No, 1 = Yes) | Diabetes accelerates atherogenesis and damages coronary microvasculature. |
| `ejection_fraction` | Percentage of blood leaving the left ventricle during contraction | Percentage (integer) | Key indicator of systolic function. Lower percentages (< 40%) indicate impaired pumping. |
| `high_blood_pressure` | History of hypertension | Binary (0 = No, 1 = Yes) | Elevated systemic resistance increases ventricular workload, leading to hypertrophy. |
| `platelets` | Platelet count in the blood | kiloplatelets/mL (float) | Platelet dysfunction can influence thrombotic risk. |
| `serum_creatinine` | Concentration of creatinine in the blood serum | mg/dL (float) | Biomarker of renal clearance. Impaired kidney function strongly correlates with adverse cardiac outcomes. |
| `serum_sodium` | Concentration of sodium in the blood serum | mEq/L (integer) | Severe hyponatremia is a critical prognostic factor in advanced heart failure. |
| `sex` | Biological sex of the patient | Binary (0 = Female, 1 = Male) | Gender-specific cardiovascular patterns and hormone protective features. |
| `smoking` | Current or past smoking habits | Binary (0 = Non-smoker, 1 = Smoker) | Nicotine and carbon monoxide cause endothelial dysfunction and vasoconstriction. |
| `time` | Follow-up period in days | Days (integer) | Duration of observation, reflecting the survival baseline. |
| `DEATH_EVENT` | Patient mortality during follow-up (Target) | Binary (0 = Survived, 1 = Deceased) | The primary binary classification objective. |

---

## Data Analysis & Preprocessing

1. **Target Distribution & Class Imbalance**:
   - Survived (`0`): 203 patients (67.9%)
   - Deceased (`1`): 96 patients (32.1%)
   - A visual distribution count plot is constructed using Seaborn to highlight this inherent class imbalance, which significantly affects model performance.
2. **Feature Scaling**:
   - Tabular clinical features present highly varying physical scales (e.g., platelets are in the hundreds of thousands, while serum creatinine is around 1.0).
   - `StandardScaler` from scikit-learn is applied to continuous variables to center the data around zero mean and unit variance. This step is critical for distance-based classifiers (SVM) and gradient-descent optimization (ANN).
3. **Train-Test Split**:
   - The dataset is split into training (70%) and testing (30%) sets.
   - The test set contains 90 patient samples (61 survived, 29 deceased).

---

## Machine Learning Models & Architectures

### 1. Support Vector Classifier (SVC)
The Support Vector Machine uses a non-linear Radial Basis Function (RBF) kernel to project features into a higher-dimensional space where classes become linearly separable.
- **Kernel**: `rbf` (Radial Basis Function)
- **Regularization Parameter (C)**: `1.0`
- **Gamma**: `scale`
- **Decision Boundary**: One-vs-Rest (`ovr`)

### 2. Artificial Neural Network (ANN)
A multilayer feedforward network built using TensorFlow Keras, regularized with dropout layers and optimized with early stopping to prevent overfitting on the small patient cohort.
- **Layers**:
  - **Input Layer**: Dense, 16 units, Uniform initialization, ReLU activation, 12 inputs.
  - **Hidden Layer 1**: Dense, 8 units, Uniform initialization, ReLU activation.
  - **Dropout 1**: Rate = 0.25
  - **Hidden Layer 2**: Dense, 8 units, Uniform initialization, ReLU activation.
  - **Dropout 2**: Rate = 0.50
  - **Output Layer**: Dense, 1 unit, Uniform initialization, Sigmoid activation (for binary probability output).
- **Compilation & Training Parameters**:
  - **Optimizer**: `Adam` (adaptive learning rate)
  - **Loss Function**: `binary_crossentropy`
  - **Training Strategy**: Up to 100 epochs with a batch size of 25.
  - **Validation Split**: 25% of training data used for monitoring validation loss.
  - **Early Stopping Callback**: Monitored validation loss with a patience of 20 epochs and restoration of best model weights.

---

## Model Evaluation & Performance

The models were evaluated on the held-out test set containing 90 samples.

### Support Vector Classifier (SVC) Results
The SVC model matches the objective specifications, establishing balanced classifications across both classes.

```text
              precision    recall  f1-score   support

           0       0.86      0.89      0.87        61
           1       0.74      0.69      0.71        29

    accuracy                           0.82        90
   macro avg       0.80      0.79      0.79        90
weighted avg       0.82      0.82      0.82        90
```

- **Overall Test Accuracy**: `82.0%`
- **Class 1 (Deceased) Recall**: `69.0%` (high significance for medical screening applications)

### Artificial Neural Network (ANN) Results
The ANN model struggled heavily due to the dataset's small sample size and class imbalance.

```text
              precision    recall  f1-score   support

           0       0.69      1.00      0.81        61
           1       1.00      0.03      0.07        29

    accuracy                           0.69        90
   macro avg       0.84      0.52      0.44        90
weighted avg       0.79      0.69      0.57        90
```

- **Overall Test Accuracy**: `69.0%`
- **Class 1 (Deceased) Recall**: `3.0%` (the model nearly always predicts survival)

---

## Critical Analytical Insights

> [!IMPORTANT]
> **Why Support Vector Machines (SVM) Outperformed Deep Learning (ANN) in this Study:**
>
> 1. **Small Sample Size Constraint**: Tabular clinical datasets with fewer than 300 samples lack the vast training scale necessary for high-capacity deep learning models to learn robust representation hierarchies. Artificial Neural Networks have high numbers of parameters (weights and biases), making them highly prone to memorizing the majority class on small datasets.
> 2. **Extreme Sensitivity to Class Imbalance**: In small, imbalanced datasets, gradient-descent optimization in neural networks tends to settle quickly in local minima by constantly predicting the majority class (survived, `0`), resulting in the extremely low recall (`3.0%`) for the positive class. SVM regularization parameter $C$ and margin optimization effectively balance the decision boundaries even when the sample counts differ.
> 3. **The Kernel Trick Efficiency**: Non-linear kernels in Support Vector Machines construct decision boundaries by maximizing margins between support vectors. This mathematical framework prevents overfitting and demonstrates structural stability on small tabular datasets, outperforming deep architectures.

---

## Getting Started

### Prerequisites
Install the required libraries to run the notebook:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

### Running the Notebook
1. Clone this repository to your local machine.
2. Open your terminal in the directory and launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open `heart_failure_prediction.ipynb` and execute the cells sequentially to reproduce the visualizations, model training, and performance metrics.
