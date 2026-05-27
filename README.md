# ✈️ Airline Passenger Satisfaction Prediction & Sri Lankan Airlines Themed Dashboard

An end-to-end Machine Learning project to predict airline passenger satisfaction using survey responses and flight data from **129,880 passengers**. The project features a comparison of classification models (Logistic Regression vs. Random Forest) and includes a professional, highly polished interactive dashboard themed after **Sri Lankan Airlines** (Navy Blue, Teal, and Gold/White palette).

---

## 🏆 Model Performance Summary

We trained and evaluated two classification models on a 20% test split:

| Metric | Logistic Regression | Random Forest (Best) |
| :--- | :---: | :---: |
| **Accuracy** | 87.14% | **96.28%** |
| **ROC AUC** | 0.9332 | **0.9938** |
| **Precision (Satisfied)** | 86.85% | **97.02%** |
| **Recall (Satisfied)** | 83.18% | **94.40%** |
| **F1-Score** | 84.98% | **95.69%** |

*Note: The Random Forest pipeline achieves **96.28% accuracy**, correctly predicting satisfaction status for 25,011 out of 25,976 test passengers, with only 965 errors.*

---

## 🎨 Sri Lankan Airlines Themed Dashboard

The project includes an interactive **Streamlit dashboard** designed with a premium, light-mode aesthetic inspired by the branding of **Sri Lankan Airlines**. It utilizes deep navy blues, elegant teals, clean white backgrounds, and warm gold accents.

### 🌐 Dashboard Pages
1. **🏠 Home / Overview**: Key KPI metric cards (Total Records, Best Model Accuracy, etc.), a beautifully styled Random Forest Feature Importance chart, and project-wide insights.
2. **🎯 Live Prediction**: An interactive form to input custom flight and passenger details (e.g. Travel Class, Seat Comfort, Inflight Entertainment) to predict satisfaction along with a gauge chart displaying model confidence.
3. **📁 Batch Prediction**: Upload a CSV file of passengers, run bulk predictions using the Random Forest model, view summary distribution charts, and download the results.
4. **⚔️ Model Comparison**: Side-by-side performance evaluation including interactive ROC curves, Confusion Matrices, and a Radar chart comparing metrics.
5. **📊 EDA Insights**: Structured tabs exploring all 15 exploratory data analysis plots, from class distributions to service correlation heatmaps.

---

## 📁 Repository Structure

```
├── .streamlit/
│   └── config.toml                  # Streamlit global theme configuration (Light Mode Navy/White)
├── archive/
│   ├── airline_passenger_satisfaction.csv   # Dataset (129,880 records)
│   └── data_dictionary.csv          # Field descriptions
├── dashboard/
│   ├── app.py                       # Main Streamlit application (Home Page)
│   ├── pages/
│   │   ├── 1_Live_Prediction.py    # Live passenger prediction interface
│   │   ├── 2_Batch_Prediction.py   # Bulk CSV upload and prediction
│   │   ├── 3_Model_Comparison.py   # ROC, Confusion Matrix, Radar Comparison
│   │   └── 4_EDA_Insights.py       # 15 Interactive EDA plot view tabs
│   └── utils/
│       ├── loader.py                # Model & data loading utilities (cached)
│       └── styles.py                # Shared CSS and UI styling definitions
├── models/
│   ├── lr_pipeline.pkl              # Trained Logistic Regression pipeline
│   ├── label_encoder.pkl            # Label encoder for target column
│   └── column_order.json            # Expected feature column order
├── plots/                           # Generated EDA and Model Performance plots (15 images)
├── train_models.py                  # Model training and saving script
├── test_models.py                   # Model evaluation and metrics generation script
├── generate_plots.py                # Plot generation script
├── .gitignore                       # Git ignore file (excludes the ~192MB Random Forest model)
└── README.md                        # Project documentation (this file)
```

> **Note**: The Random Forest model pickle file (`models/rf_pipeline.pkl`) is approximately 192MB and exceeds GitHub's single-file upload limit of 100MB, so it is ignored by default in `.gitignore`. You can re-generate it locally by running the training script.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/ravindudilshaan01/Airline-Passenger-Satisfaction.git
cd Airline-Passenger-Satisfaction
```

### 2. Install dependencies
Ensure you have Python 3.8+ installed. Install the required libraries:
```bash
pip install -r requirements.txt
```
*(Or manually install: `pip install streamlit plotly pandas numpy scikit-learn pillow matplotlib seaborn`)*

### 3. Re-train Models & Generate Plots (Optional)
If you need to re-generate the Random Forest model or plots:
```bash
python train_models.py
python generate_plots.py
```

### 4. Run the Dashboard
Start the local Streamlit development server:
```bash
streamlit run dashboard/app.py
```
Open **http://localhost:8501** in your web browser.
