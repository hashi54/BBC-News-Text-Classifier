# 📰 BBC News Text Classifier

A Natural Language Processing (NLP) project that classifies BBC news articles into predefined categories using both **Traditional Machine Learning (Random Forest + TF-IDF)** and **Deep Learning (LSTM)**. The project also includes a **Streamlit web application** for real-time text classification.

---

## 📌 Features

- Classifies BBC news articles into 5 categories
- Two prediction models:
  - Random Forest with TF-IDF
  - LSTM Neural Network
- Text preprocessing using NLTK
- Interactive Streamlit web interface
- Displays prediction results with confidence score (LSTM)
- Model serialization using Joblib and TensorFlow

---

## 📂 Project Structure

```
BBC-News-Text-Classifier/
│
├── app.py                         # Streamlit application
├── preprocess.py                  # Text preprocessing functions
├── ml.py                          # Random Forest training
├── lstm.py                        # LSTM model training
├── transformer.py                 # Experimental BERT implementation
├── requirements.txt
│
├── models/
│   ├── bbc_text_classifier_rf.pkl
│   ├── bbc_text_classifier_lstm.h5
│   ├── lstm_tokenizer.pkl
│   └── lstm_label_encoder.pkl
│
├── data/
│   └── bbc-text.csv
│
└── README.md
```

---

# 📊 Dataset

Dataset: **BBC News Classification Dataset**

The dataset contains news articles from the BBC grouped into five categories.

| Category |
|----------|
| Business |
| Entertainment |
| Politics |
| Sport |
| Tech |

Each record contains:

- News article text
- Corresponding category label

---

# ⚙️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- TensorFlow / Keras
- NLTK
- Pandas
- NumPy
- Joblib

---

# 🧹 Text Preprocessing

The preprocessing pipeline includes:

- Tokenization
- Part-of-Speech (POS) Tagging
- Lemmatization
- Stopword Removal

Example:

### Original

```
The players were playing brilliantly in the tournament.
```

### Processed

```
player play brilliantly tournament
```

---

# 🤖 Models Used

## 1️⃣ Random Forest Classifier

Feature Extraction:

- TF-IDF Vectorization
- Maximum Features: 10,000
- Unigrams and Bigrams

Classifier:

- Random Forest
- 100 Decision Trees

Evaluation:

- Stratified 5-Fold Cross Validation

---

## 2️⃣ LSTM Neural Network

Architecture:

```
Embedding Layer
      ↓
LSTM (128)
      ↓
Dropout
      ↓
LSTM (64)
      ↓
Dropout
      ↓
Dense (32)
      ↓
Softmax (5)
```

Training Features:

- Early Stopping
- Adam Optimizer
- Sparse Categorical Crossentropy

---

# 🌐 Streamlit Application

The application allows users to:

- Enter a news article
- Choose a prediction model
- Predict the news category instantly

### Models Available

- Random Forest (TF-IDF)
- LSTM

LSTM additionally displays the prediction confidence score.

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/BBC-News-Text-Classifier.git
```

Move into the project folder

```bash
cd BBC-News-Text-Classifier
```

Install dependencies

```bash
pip install -r requirements.txt
```

Download NLTK resources (first time only)

```python
import nltk

nltk.download("stopwords")
nltk.download("punkt")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger")
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

# 📈 Workflow

```
               BBC Dataset
                    │
                    ▼
          Text Preprocessing
                    │
      ┌─────────────┴─────────────┐
      ▼                           ▼
TF-IDF + Random Forest       Tokenizer + LSTM
      │                           │
      ▼                           ▼
 Save Model (.pkl)          Save Model (.h5)
      │                           │
      └─────────────┬─────────────┘
                    ▼
             Streamlit Web App
                    │
             User Input Text
                    │
              Category Prediction
```

---

# 📸 Demo

### Streamlit Interface

- Enter news article
- Select model
- Click **Predict Category**
- View predicted category
- View confidence score (LSTM)

---

# 📌 Future Improvements

- Fine-tune BERT for higher accuracy
- Deploy the application on Streamlit Community Cloud
- Add probability charts
- Compare model performance visually
- Support additional news datasets

---

# 📚 Learning Outcomes

This project demonstrates:

- Natural Language Processing
- Text Preprocessing
- TF-IDF Feature Engineering
- Random Forest Classification
- Deep Learning with LSTM
- Model Serialization
- Streamlit Deployment
- End-to-End Machine Learning Pipeline

---

# 👨‍💻 Author

**Ismail Hashim**

- GitHub: https://github.com/hashi54
- LinkedIn: *(Add your LinkedIn profile here)*

---

## ⭐ If you found this project helpful, consider giving it a star on GitHub!
