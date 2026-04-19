# Skin Disease Classifier

## 📌 Project Description

DermAI is an AI-powered web application that classifies skin diseases using deep learning.
Users can upload a skin image, and the model predicts the disease type along with a confidence score.

---

## 🚀 Features

* 📷 Upload skin images
* 🤖 AI-based disease prediction
* 📊 Confidence score display
* 🔥 Grad-CAM heatmap visualization
* 🌐 Interactive web interface using Streamlit

---

## 🧠 Model Details

* **Model:** MobileNetV2 (Transfer Learning)
* **Framework:** TensorFlow / Keras
* **Dataset:** HAM10000

### Classes:

* Eczema-like Nevi
* Melanoma
* Psoriasis-like Keratosis
* Acne / AK

---

## 📂 Project Structure

```
skin-disease-classifier/
│── app.py
│── train.py
│── model.py
│── data_preprocessing.py
│── requirements.txt
│── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository

```
git clone https://github.com/lakshmi1407-G/skin-disease-classifier.git
cd skin-disease-classifier
```

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```
streamlit run app.py
```

👉 Open in browser: http://localhost:8501

---

## 🧪 Model Training (Optional)

```
python train.py --csv data/HAM10000_metadata.csv --img_dir data/HAM10000_images_part_1 data/HAM10000_images_part_2 --output models/
```

---

## 📸 Output

* Predicted disease name
* Confidence percentage
* Grad-CAM heatmap visualization

---

## ⚠️ Note

* Dataset and trained model files are not included in this repository due to large size.
* Please download the dataset separately.

---

## ⚠️ Disclaimer

This project is for educational and research purposes only.
It is NOT a substitute for professional medical diagnosis.

---
# 🧠 DermAI — Skin Disease Classifier

## 📌 Project Description

DermAI is an AI-powered web application that classifies skin diseases using deep learning.
Users can upload a skin image, and the model predicts the disease type along with a confidence score.

---

## 🚀 Features

* 📷 Upload skin images
* 🤖 AI-based disease prediction
* 📊 Confidence score display
* 🔥 Grad-CAM heatmap visualization
* 🌐 Interactive web interface using Streamlit

---

## 🧠 Model Details

* **Model:** MobileNetV2 (Transfer Learning)
* **Framework:** TensorFlow / Keras
* **Dataset:** HAM10000

### Classes:

* Eczema-like Nevi
* Melanoma
* Psoriasis-like Keratosis
* Acne / AK

---

## 📂 Project Structure

```
skin-disease-classifier/
│── app.py
│── train.py
│── model.py
│── data_preprocessing.py
│── requirements.txt
│── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository

```
git clone https://github.com/lakshmi1407-G/skin-disease-classifier.git
cd skin-disease-classifier
```

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```
streamlit run app.py
```

👉 Open in browser: http://localhost:8501

---

## 🧪 Model Training (Optional)

```
python train.py --csv data/HAM10000_metadata.csv --img_dir data/HAM10000_images_part_1 data/HAM10000_images_part_2 --output models/
```

---

## 📸 Output

* Predicted disease name
* Confidence percentage
* Grad-CAM heatmap visualization

---

## ⚠️ Note

* Dataset and trained model files are not included in this repository due to large size.
* Please download the dataset separately.

---

## ⚠️ Disclaimer

This project is for educational and research purposes only.
It is NOT a substitute for professional medical diagnosis.

---

## 👨‍💻 Author

GOKULALAKSHMI R

---

## ⭐ Acknowledgements

* HAM10000 Dataset
* TensorFlow
* Keras
* Streamlit


