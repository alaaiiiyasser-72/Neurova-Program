# Toxic Comment Classification Using LSTM

A Deep Learning NLP project that detects and classifies toxic comments into six categories using a Multi-Label LSTM model built with PyTorch.

The project includes text preprocessing, vocabulary construction, sequence encoding, model training, threshold optimization, model evaluation, and an interactive Streamlit application.

---

## Project Overview

Online platforms contain user-generated content that may include toxic or harmful language. Automatically identifying such content can help improve online discussions and create safer digital environments.

This project aims to build a multi-label text classification model that detects six types of toxic comments.

A single comment can belong to more than one category simultaneously.

### Classification Labels

| Label | Description |
|---|---|
| Toxic | Generally offensive or harmful comments |
| Severe Toxic | Highly offensive or aggressive comments |
| Obscene | Comments containing obscene language |
| Threat | Comments expressing threats |
| Insult | Comments containing personal insults |
| Identity Hate | Comments targeting an identity group |

---

## Dataset

The project uses the **Jigsaw Toxic Comment Classification Dataset**.

The dataset contains user comments collected from Wikipedia discussions.

### Dataset Files

- `train.csv`: Training comments and their labels.
- `test.csv`: Comments used for the competition test set.
- `test_labels.csv`: Labels for the competition test set.
- `sample_submission.csv`: Sample submission format.

The training dataset contains six binary target columns, making this a multi-label classification problem.

---

## Project Workflow

The project follows these main stages:

1. Data Loading and Exploration
2. Text Cleaning and Preprocessing
3. Vocabulary Construction
4. Sequence Encoding and Padding
5. Multi-Label Data Splitting
6. LSTM Model Development
7. Model Training
8. Threshold Optimization
9. Model Evaluation
10. Streamlit Application Development

---

## Data Preprocessing

Several preprocessing steps were applied to prepare the text data:

- Converting text to lowercase.
- Removing HTML tags.
- Removing URLs.
- Cleaning special characters.
- Removing unnecessary text symbols.
- Building a vocabulary from the training data.
- Converting words into numerical sequences.
- Padding and truncating sequences to a fixed length.

### Vocabulary Configuration

| Parameter | Value |
|---|---:|
| Maximum Vocabulary Size | 30,000 |
| Maximum Sequence Length | 256 |
| Padding Token | 0 |
| Unknown Token | 1 |

The vocabulary is constructed using training data to avoid data leakage.

---

## Data Splitting

The training data was divided into three subsets:

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Testing | 10% |

`MultilabelStratifiedShuffleSplit` was used to preserve the distribution of the six target labels across the subsets.

This is particularly important because the dataset contains imbalanced classes.

---

## Model Architecture

A Recurrent Neural Network architecture based on Long Short-Term Memory (LSTM) was implemented using PyTorch.

### Architecture

```text
Input Text
    |
    v
Tokenized Sequences
    |
    v
Embedding Layer
    |
    v
LSTM Layer 1
    |
    v
LSTM Layer 2
    |
    v
Dropout Layer
    |
    v
Fully Connected Layer
    |
    v
6 Output Logits
    |
    v
Sigmoid Activation
    |
    v
Multi-Label Predictions
```

### Model Configuration

| Component | Configuration |
|---|---|
| Embedding Dimension | 128 |
| Hidden Size | 128 |
| Number of LSTM Layers | 2 |
| Dropout | 0.3 |
| Output Classes | 6 |
| Loss Function | BCEWithLogitsLoss |
| Optimizer | Adam |

### Handling Class Imbalance

The dataset contains significantly fewer examples for some toxicity categories, especially `threat` and `identity_hate`.

To address this issue, class-specific positive weights (`pos_weight`) were calculated and used with `BCEWithLogitsLoss`.

This helps the model account for the imbalance between positive and negative samples.

---

## Model Training

The LSTM model was trained using PyTorch.

The training process includes:

- Mini-batch training using DataLoader.
- Adam optimization.
- Weighted Binary Cross-Entropy loss.
- Validation loss monitoring.
- Saving the best model checkpoint.

The model produces six independent output logits, one for each toxicity category.

---

## Threshold Optimization

Instead of applying a fixed threshold of 0.5 to every class, individual classification thresholds were optimized using the validation set.

The Precision-Recall Curve was used to identify the threshold that maximizes the F1-score for each label.

The optimized thresholds are saved in:

```text
models/checkpoints/lstm_thresholds.npy
```

Using class-specific thresholds allows the model to account for differences in class distributions and prediction behavior.

The validation set is used for threshold optimization, while the test set is reserved for final evaluation.

---

## Model Evaluation

The model is evaluated using multiple metrics to provide a more complete understanding of its performance.

### Evaluation Metrics

- **Precision:** Measures how many predicted positive samples are actually positive.
- **Recall:** Measures how many actual positive samples are correctly identified.
- **F1-Score:** Harmonic mean of Precision and Recall.
- **ROC-AUC:** Measures the model's ability to distinguish between positive and negative samples.
- **PR-AUC:** Evaluates the Precision-Recall trade-off, particularly useful for imbalanced datasets.
  
### ROC-AUC and PR-AUC Scores

The following table presents the ROC-AUC and PR-AUC scores for each toxicity category, evaluated on the test set.

| Class | ROC-AUC | PR-AUC |
|---|---:|---:|
| Toxic | 97.39% | 87.88% |
| Severe Toxic | 98.97% | 41.81% |
| Obscene | 98.89% | 86.47% |
| Threat | 98.39% | 26.59% |
| Insult | 98.49% | 76.67% |
| Identity Hate | 97.50% | 32.62% |

ROC-AUC measures the model's ability to distinguish between positive and negative samples, while PR-AUC evaluates the trade-off between precision and recall.

PR-AUC is particularly important for this dataset because of the significant class imbalance, especially in minority categories such as Threat and Identity Hate.


### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Toxic | 81.27% | 76.91% | 79.03% |
| Severe Toxic | 40.00% | 71.25% | 51.24% |
| Obscene | 74.10% | 84.97% | 79.16% |
| Threat | 32.50% | 54.17% | 40.63% |
| Insult | 67.80% | 78.55% | 72.78% |
| Identity Hate | 34.80% | 50.35% | 41.16% |

The generated report is saved in:

```text
reports/lstm_test_classification_report.csv
```

### ROC Curves

ROC curves are used to evaluate the classification performance of the model across different thresholds.

![ROC Curves](results/figures/roc_curves.png)

### Training and Validation Loss

The loss curves help monitor the training process and compare training performance with validation performance.

![Training and Validation Loss](results/figures/lstm_training_curve.png)

---

## Streamlit Application

An interactive web application was developed using Streamlit.

Users can enter a comment and receive predictions for all six toxicity categories.

The application displays:

- Predicted toxicity categories.
- Detection status for each category.
- Prediction confidence scores.

### Run the Application

```bash
streamlit run app/app.py
```

---

## Project Structure

```text
Toxic_Comment_Classification/
│
├── app/
│   ├── app.py
│   ├── components.py
│   └── utils.py
│
├── assets/
│   ├── app_home.png
│   ├── prediction_result.png
│   └── multiple_labels.png
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── checkpoints/
│       ├── best_lstm_model.pth
│       ├── lstm_thresholds.npy
│       └── vocabulary.json
│
├── notebooks/
│   ├── EDA.ipynb
│   └── LSTM_Model.ipynb
│
├── reports/
│   ├── lstm_test_classification_report.csv
│   └── lstm_test_auc_report.csv
│
├── results/
│   └── figures/
│       ├── roc_curves.png
│       ├── precision_recall_curves.png
│       └── lstm_training_validation_loss.png
│
├── src/
│   ├── config.py
│   │
│   ├── data/
│   │   └── load_data.py
│   │
│   ├── preprocessing/
│   │   ├── clean_text.py
│   │   ├── prepare_data.py
│   │   ├── prepare_sequences.py
│   │   └── preprocessing.py
│   │
│   ├── models/
│   │   ├── lstm_model.py
│   │   └── train.py
│   │
│   └── evaluation/
│       └── metrics.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning model development |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Evaluation metrics and data splitting |
| Matplotlib | Data visualization |
| Streamlit | Interactive web application |
| Jupyter Notebook | Experimentation and analysis |

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/alaaiiiyasser-72/Toxic_Comment_Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd Toxic_Comment_Classification
```

### 3. Create a Virtual Environment

```bash
python -m venv toxic-classification
```

Activate the environment:

**Linux / WSL:**

```bash
source toxic-classification/bin/activate
```

**Windows:**

```bash
toxic-classification\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app/app.py
```

---

## Strengths

- Multi-label classification supporting six toxicity categories.
- LSTM architecture capable of learning sequential text patterns.
- Class imbalance handling using positive class weights.
- Multi-label stratified data splitting.
- Class-specific threshold optimization.
- Evaluation using multiple classification metrics.
- Interactive Streamlit application.

---

## Limitations

- Performance may vary across different toxicity categories because of class imbalance.
- Rare categories, such as threats and identity hate, are more challenging to classify.
- LSTM models may struggle with complex context, sarcasm, and subtle language.
- The model's predictions depend on the quality and representation of the training dataset.

---

## Future Improvements

- Experiment with Bidirectional LSTM and GRU architectures.
- Compare LSTM performance with Transformer-based models.
- Improve minority-class detection.
- Explore advanced text representation techniques.
- Perform further hyperparameter tuning.
- Improve model explainability and prediction interpretation.

---

## Application Screenshots

### Home Page
![Home Page](assets/app_home.png)

### Prediction Results
![Prediction Results](assets/prediction_result.png)

### Multiple Labels Detection
![Multiple Labels](assets/multiple_labels.png)

## Author

**Alaa Ibrahim**

Computer Science Student | AI & Machine Learning Enthusiast

GitHub: [alaaiiiyasser-72](https://github.com/alaaiiiyasser-72)

---

## Acknowledgments

This project uses the Jigsaw Toxic Comment Classification dataset, originally provided for a Kaggle competition.
