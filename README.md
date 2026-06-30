# ✈️ Airline Passenger Satisfaction Predictor
 
An end-to-end Deep Learning project that predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied** based on flight experience and service ratings, using an Artificial Neural Network (ANN) built with TensorFlow/Keras and deployed as an interactive Streamlit web app.
 
---
 
## 📌 Overview
 
This project covers the complete ML lifecycle:
 
- Data cleaning & preprocessing
- Feature engineering with `ColumnTransformer` (OneHotEncoding + StandardScaling)
- ANN architecture design with Batch Normalization & Dropout
- Hyperparameter tuning using **Optuna**
- Model training & evaluation
- Deployment as a live, interactive **Streamlit** app
**Test Accuracy:** ~93.8%
 
---
 
## 🧠 Model Architecture
 
A Multi-Layer Perceptron (ANN) trained with:
 
- 3 hidden layers (`tanh` activation, He/Glorot initialization)
- Batch Normalization after each hidden layer
- Dropout for regularization
- L2 regularization on dense layers
- **Optimizer:** RMSprop (Optuna-tuned learning rate ≈ 0.0068)
- **Early Stopping** on validation accuracy
Hyperparameters (learning rate, number of layers, units per layer, dropout rate, activation function, optimizer) were tuned automatically using **Optuna** across 20 trials.
 
---
 
## 📊 Dataset
 
The model is trained on the [Airline Passenger Satisfaction dataset](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (~130,000 records), using features such as:
 
- Demographics: `Gender`, `Customer Type`, `Age`, `Type of Travel`
- Flight info: `Flight Distance`, `Departure Delay`, `Arrival Delay`
- Service ratings (0–5): Inflight wifi, Online boarding, Seat comfort, Inflight entertainment, On-board service, Leg room, Baggage handling, Checkin service, Cleanliness, and more
> Note: `Class` is present in the raw data but was not included in the final feature set used by the trained model.
 
---
 
## 🗂️ Project Structure
 
```
.
├── notebook.ipynb        # EDA, preprocessing, model training & tuning
├── app.py                 # Streamlit web app
├── preprocessor.pkl       # Fitted ColumnTransformer (OHE + StandardScaler)
├── model.keras             # Trained ANN model
├── requirements.txt        # Python dependencies
└── README.md
```
 
---
 
## ⚙️ Installation & Setup
 
### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```
 
### 2. Create and activate a virtual environment
```bash
conda create -n airline_app python=3.11 -y
conda activate airline_app
```
 
### 3. Install dependencies
```bash
pip install -r requirements.txt
```
 
### 4. Run the Streamlit app
```bash
streamlit run app.py
```
 
The app will open in your browser at `http://localhost:8501`.
 
---
 
## 🚀 How It Works
 
1. Enter passenger details (demographics, flight info, delays).
2. Rate the flight experience across 14 service categories (0–5).
3. Click **Predict Satisfaction**.
4. The app returns a satisfaction probability and a prediction: **Satisfied** or **Neutral/Dissatisfied**.
---
 
## 🛠️ Tech Stack
 
- **Python**
- **TensorFlow / Keras** — ANN model
- **scikit-learn** — preprocessing pipeline
- **Optuna** — hyperparameter optimization
- **Pandas / NumPy** — data handling
- **Streamlit** — web app deployment
---
 
## 📈 Results
 
| Metric              | Score   |
|---------------------|---------|
| Train Accuracy      | 93.79%  |
| Validation Accuracy | 93.69%  |
| Test Accuracy       | 93.83%  |
 
---
 
## 🙏 Acknowledgements
 
Special thanks to my mentors and [Innomatics Research Labs](https://www.linkedin.com/company/innomatics-research-labs/) for the guidance and learning environment that made this project possible.
 
---
 
## 📬 Connect
 
If you found this project useful or have feedback, feel free to connect or open an issue.
