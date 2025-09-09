# BreastCancer_Classification  

This project implements a **classification pipeline** on the **Breast Cancer Wisconsin (Diagnostic) dataset**, leveraging three widely used machine learning algorithms:  

- **KNN (K-Nearest Neighbors)** → k = 3, 7, 11  
- **MLP (Multi Layer Perceptron)** → 1 hidden layer (32 neurons), 2 hidden layers (32-32 neurons), 3 hidden layers (32-32-32 neurons)  
- **Naive Bayes (GaussianNB)**  

The goal is to preprocess the dataset, apply different models, and evaluate their performance using multiple evaluation metrics.  

---

## 📂 Project Structure  
- **BreastCancer_Classification.ipynb** → Jupyter Notebook containing all preprocessing, model training, and evaluation steps.  
- **Dataset** → [Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/ml/datasets/breast+cancer+wisconsin+(original)) from the UCI Machine Learning Repository.  

---

## ⚙️ Technologies Used  
- **Python 3.x**  
- **Pandas / NumPy** → Data manipulation and numerical operations  
- **Scikit-learn** → Machine learning algorithms, preprocessing, evaluation metrics  
- **Matplotlib / Seaborn** → Data visualization  

---

## 🔎 Methodology  

### 1. Data Loading and Exploration  
- The Breast Cancer dataset is loaded from UCI repository.  
- Dataset includes both **numerical** and **categorical** attributes.  
- Attribute distributions, missing values, and unique values are inspected.  

### 2. Preprocessing  
- **Categorical → Numerical**: Diagnosis labels are encoded (Malignant = 1, Benign = 0).  
- **Feature Scaling**: StandardScaler is applied to normalize numeric features.  
- Irrelevant identifiers (e.g., patient IDs) are removed.  

### 3. Algorithms  

#### 🟢 KNN (K-Nearest Neighbors)  
- A distance-based classifier that assigns a class label based on the **k nearest neighbors** in the training set.  
- Distance is typically measured using Euclidean distance.  
- **Why k = 3, 7, 11?**  
  - Odd values are chosen to avoid ties.  
  - Smaller k (3) → more sensitive to local patterns, risk of overfitting.  
  - Larger k (11) → more generalized, but may lose finer details.  

#### 🟠 MLP (Multi Layer Perceptron)  
- A feed-forward artificial neural network with fully connected layers.  
- Consists of input → hidden layer(s) → output.  
- Each neuron applies a linear transformation + activation function.  
- In this project, three network depths were tested:  
  - 1 hidden layer (32 neurons)  
  - 2 hidden layers (32-32 neurons)  
  - 3 hidden layers (32-32-32 neurons)  
- Increasing depth increases capacity to learn complex patterns but also risk of overfitting.  

#### 🔵 Naive Bayes (GaussianNB)  
- A probabilistic classifier based on **Bayes’ theorem**.  
- Assumes all features are **independent** (“naive” assumption).  
- GaussianNB assumes continuous features follow a **normal distribution**.  
- Extremely fast, simple, and effective even on small datasets.  

### 4. Evaluation  
For each algorithm, the following performance metrics are computed:  
- **Accuracy**  
- **Precision**  
- **Recall**  
- **F1-score**  

Classification reports are generated for a comprehensive performance comparison.  

### 5. Results and Analysis  
- KNN performance is compared across different k values.  
- MLP performance is analyzed with respect to network depth.  
- Naive Bayes is evaluated as a baseline probabilistic classifier.  
- Metrics are consolidated in a comparison table for better interpretability.  

---

## 🚀 How to Run  

Clone the repository and open the notebook in Jupyter or Google Colab:  
```bash
git clone <repo-link>
cd BreastCancer_Classification
jupyter notebook BreastCancer_Classification.ipynb
```

If dependencies are missing, install them with:  
```bash
pip install -r requirements.txt
```

Or manually:  
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## 📊 Example Results  

The following metrics were calculated for each classifier:  
- KNN (k=3,7,11)  
- MLP (1/2/3 hidden layers)  
- Naive Bayes  

Results demonstrate how model complexity and parameter tuning affect classification performance.  

---

## 📌 Conclusion  

This project illustrates the **end-to-end workflow of a supervised classification task**, from raw data preprocessing to training multiple models and evaluating them with different performance metrics.  
It provides a hands-on comparison between **distance-based (KNN)**, **neural network-based (MLP)**, and **probabilistic (Naive Bayes)** approaches to medical diagnosis prediction.  

