# ✍️ Next-Word Predictor

A deep learning web application that predicts upcoming words in real time using a **2-layer Stacked Long Short-Term Memory (LSTM)** neural network built with TensorFlow and Keras.




> **🚀 Live App:** [https://nextword-predictor-a2z.streamlit.app](https://nextword-predictor-a2z.streamlit.app)


## 📸 Demo & Results

### Interactive Streamlit UI
![ContextFlow Streamlit UI 1](assets/ui1.png)

![ContextFlow Streamlit UI 2](assets/ui2.png)

### Model Training & Evaluation
| Training & Validation Curves | Model Evaluation & Sample Outputs |
| :---: | :---: |
| ![Training Curves](assets/result1.jpg) | ![Evaluation Output](assets/result2.jpg) |

## ✨ Key Features
- **Multi-Word Sequence Generation:** Predicts 1 to 10 consecutive words from any user-provided starting phrase.
- **Top-3 Probability Breakdown:** Displays real-time confidence bars for the top 3 next-word candidates while filtering out `<OOV>` tokens.
- **Interactive Web Interface:** Built with Streamlit, featuring highlighted predictions and one-click sample prompts.
- **Recruiter Inspection Mode:** Append `?view=recruiter` to the app URL to unlock model architecture and hyperparameter details in the sidebar.



## 🧠 Model Architecture
| Layer | Configuration | Output Shape |
| :--- | :--- | :--- |
| **Input Layer** | Context Window = 20 words | `(None, 20)` |
| **Embedding Layer** | 128 dimensions (20,000 active vocabulary) | `(None, 20, 128)` |
| **LSTM Layer 1** | 256 units (`return_sequences=True`) | `(None, 20, 256)` |
| **Dropout Layer 1** | Rate = `0.2` | `(None, 20, 256)` |
| **LSTM Layer 2** | 128 units (`return_sequences=False`) | `(None, 128)` |
| **Dropout Layer 2** | Rate = `0.2` | `(None, 128)` |
| **Dense Output Layer** | 20,001 units (`softmax` activation) | `(None, 20001)` |

- **Optimizer:** Adam (`learning_rate=0.001`, `clipnorm=1.0`)
- **Loss Function:** Sparse Categorical Crossentropy



## 📂 Project Structure
```text
next-word-predictor-lstm/
├── models/
│   ├── best_next_word_model.keras   # Trained Stacked LSTM model
│   └── tokenizer.pkl                # Fitted Keras Tokenizer
├── notebooks/
│   └── train_next_word_lstm.ipynb   # Data preprocessing & model training notebook
├── app.py                           # Streamlit web application
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
├── .gitignore                       # Ignored environment & system files
└── README.md                        # Project documentation


```

## 🛠️ Local Setup & Installation
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd next-word-predictor-lstm
   ```

2. **Create and activate a virtual environment (Python 3.12 recommended):**
   ```bash
   python3.12 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

## 👨‍💻 Author
**Dev Kumar**  
- GitHub: [bcam2dev](https://github.com)  
- Licensed under the [MIT License](LICENSE)
