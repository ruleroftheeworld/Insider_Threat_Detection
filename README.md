# 🔐 Graph-Based Insider Threat Detection with False Positive Reduction

## 📌 Overview

This project detects insider threats using graph-based behavioral analysis and reduces false positives using a multi-stage refinement approach.

It leverages the CERT Insider Threat Dataset to model user activity and identify anomalous behavior patterns.

---

## 🚀 Key Features

* 📊 Behavioral feature extraction from user activity logs
* 🕸️ Graph-based modeling (users, devices, systems)
* 🔗 Node2Vec embeddings for behavior representation
* 📉 HDBSCAN clustering for anomaly detection
* ⚠️ False Positive Reduction (core innovation)
* 📊 Before vs After anomaly comparison
* 🌐 Interactive Streamlit dashboard

---

## 🧠 Pipeline

```text
Raw Logs → Feature Engineering → Graph → Embeddings → Clustering → Refinement → Evaluation → Dashboard
```

---

## 📂 Project Structure

```
project/
│
├── data/
├── outputs/
│   ├── plots/
│   ├── embeddings.csv
│   ├── anomalies_before.csv
│   ├── anomalies_after.csv
│
├── src/
│   ├── preprocess.py
│   ├── build_graph.py
│   ├── embedding.py
│   ├── clustering.py
│   ├── refinement.py
│   ├── evaluate.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/insider-threat-detection.git
cd insider-threat-detection

pip install -r requirements.txt
```

---

## ▶️ How to Run

### Step 1: Preprocess data

```bash
python preprocess.py
```

### Step 2: Build graph

```bash
python build_graph.py
```

### Step 3: Generate embeddings

```bash
python embedding.py
```

### Step 4: Detect anomalies

```bash
python clustering.py
```

### Step 5: Reduce false positives

```bash
python refinement.py
```

### Step 6: Evaluate results

```bash
python evaluate.py
```

### Step 7: Launch dashboard

```bash
streamlit run app.py
```

---

## 📊 Results

* Detects anomalous users using clustering
* Applies behavioral filtering to reduce false positives
* Provides clear comparison:

  * Before refinement
  * After refinement

---

## 🎯 Key Innovation

> A second-stage refinement module that significantly reduces false positives using:

* Temporal consistency
* Role-based similarity
* Repeated anomaly detection
* Confidence scoring

---

## 📌 Technologies Used

* Python
* Pandas, NumPy
* NetworkX
* Node2Vec
* HDBSCAN
* Scikit-learn
* Matplotlib / Seaborn / Plotly
* Streamlit

---

## 🚧 Future Work

* Graph Neural Networks (GNNs) for adaptive detection
* Real-time anomaly detection
* Integration with SIEM systems

---

## 👨‍💻 Author

23PC14-DHARANIRAM

23PC20-JEEVIKA

23PC22-KRITANA


---

