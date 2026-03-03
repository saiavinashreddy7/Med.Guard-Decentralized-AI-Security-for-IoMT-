# 🛡️ Med-Guard: Decentralized AI Security for IoMT

Med-Guard is a decentralized AI-powered cybersecurity framework for Internet of Medical Things (IoMT) networks.  
It integrates **Deep Learning-based intrusion detection** with **Hyperledger Fabric blockchain** to detect, log, and prevent cyber attacks while ensuring data integrity and decentralization.

---

## 🚀 Key Features

- Multi-class attack detection using CNN
- Blockchain-backed tamper-resistant logging
- High AUC performance across all classes
- ROC Curve, Confusion Matrix & Loss analysis
- Modular architecture (ML + Chaincode + Backend)

---

## 🎯 Attack Classes Detected

The model classifies network traffic into:

- **Benign**
- **Exfiltration**
- **Initial Access**
- **Lateral Movement**
- **Reconnaissance**

---

# 📊 Model Performance

## 📈 ROC Curves per Class

![ROC Curve](roc_curve.png)

| Class | AUC |
|-------|------|
| Benign | 1.000 |
| Exfiltration | 0.998 |
| Initial Access | 1.000 |
| Lateral Movement | 0.993 |
| Reconnaissance | 0.999 |

The model demonstrates near-perfect separability across all attack categories.

---

## 📉 Training vs Validation Loss

![Loss Curve](loss_vs_epoch.png)

- Smooth convergence
- Low overfitting
- Strong generalization

---

## 📊 Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

High diagonal dominance indicates strong classification performance across all classes.

---

# 🏗️ System Architecture

### 🔹 Blockchain Layer
- Hyperledger Fabric
- Node.js Chaincode
- Fabric Test Network

### 🔹 AI Detection Layer
- Python
- TensorFlow / Keras
- CNN (LDCNN-based architecture)
- Scikit-learn (metrics)

### 🔹 Backend
- Python (Flask-based integration ready)
- REST API architecture

---

# 📂 Project Structure
Med-Guard-Decentralized-AI-Security-for-IoMT/
│
├── chaincode/ # Smart contracts
├── iomt-ml/ # ML training & evaluation
├── cnn_iomt_metrics.py # Model execution script
├── roc_curve.png
├── loss_vs_epoch.png
├── confusion_matrix.png
└── README.md


---

# 🛠️ Getting Started

## 1️⃣ Clone the Repository
git clone https://github.com/your-username/Med-Guard-Decentralized-AI-Security-for-IoMT.git

cd Med-Guard-Decentralized-AI-Security-for-IoMT



## 2️⃣ Setup Python Environment
python -m venv venv
venv\Scripts\activate # Windows
pip install -r requirements.txt


## 3️⃣ Run Model
python cnn_iomt_metrics.py


---

# 🔬 Research Motivation

IoMT networks are highly vulnerable to:

- Data exfiltration attacks  
- Unauthorized access  
- Lateral movement across medical devices  
- Reconnaissance scanning  

Med-Guard combines **Decentralized Trust (Blockchain)** with **Intelligent Detection (Deep Learning)** to enhance resilience in healthcare IoT ecosystems.

---

# ⚠️ Notes

- Large datasets and trained models are excluded due to GitHub size limits.
- Hyperledger Fabric infrastructure is referenced, not duplicated.
- Designed for research and educational purposes.

---

# 📜 License

MIT License

---

# 🙌 Acknowledgments

- Hyperledger Fabric Community  
- TensorFlow & Keras  
- IoMT Security Research Datasets  
- Open-source AI & Blockchain contributors  
