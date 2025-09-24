# NVDA Stock Price Prediction

This project explores **machine learning models** for predicting the stock price movement of **NVIDIA (NVDA)**.  
The notebook uses historical price data and applies classification models to forecast whether the **next day’s closing price will be higher than today’s closing price**.

---

## Features

- **Data Source**  
  - Downloads NVDA stock history using [yfinance](https://pypi.org/project/yfinance/).  
  - (Optional) Supports loading a local CSV file if yfinance is unavailable.

- **Target Variable**  
  - `Target = 1` if *Tomorrow’s Close > Today’s Close*  
  - `Target = 0` otherwise

- **Machine Learning Models**  
  - `RandomForestClassifier` (baseline and tuned versions)  
  - Probability thresholding for predictions (default 0.6 cutoff)

- **Feature Engineering**  
  - Rolling averages (`Close Ratio_<horizon>`)  
  - Trend features (`Trend_<horizon>`)  
  - Horizons: 2, 5, 60, 250, 1000 days

- **Backtesting Framework**  
  - Expanding-window backtest with a custom function  
  - Evaluates predictions on rolling test sets  
  - Metrics: precision score, class distribution

- **Visualization**  
  - Plots of predictions vs. actuals

---

## Installation

1. Clone this repository or download the notebook.  
2. Install dependencies:
   ```bash
   pip install yfinance pandas scikit-learn matplotlib
   ```
   *(Optional)* If you want to use Prophet or deep learning, install:
   ```bash
   pip install prophet tensorflow keras
   ```
3. If `yfinance` is not available or internet access is restricted, provide a local `NVDA.csv` file with columns:
   ```
   Date, Open, High, Low, Close, Volume
   ```

---

## Usage

1. Open the Jupyter Notebook:
   ```bash
   jupyter notebook predict_nvda.ipynb
   ```
2. Run all cells. The notebook will:
   - Download NVDA stock data  
   - Create target and predictor features  
   - Train and evaluate Random Forest models  
   - Perform backtesting and compute metrics  

3. To use a local CSV instead of yfinance, modify the top of the notebook:

   ```python
   import pandas as pd
   try:
       import yfinance as yf
       nvda = yf.Ticker("NVDA").history(period="max")
   except Exception as e:
       print("yfinance unavailable — loading local CSV instead")
       nvda = pd.read_csv("NVDA.csv", parse_dates=True, index_col=0)
   ```

---

## Project Structure

```
predict_nvda.ipynb   # Main notebook
README.md            # Documentation
NVDA.csv             # (Optional) Local data source if yfinance not available
```

---

## Example Results

- Baseline Random Forest (using OHLCV predictors):  
  Precision ~0.50–0.55 (depends on train/test split)

- With engineered predictors (rolling averages & trends):  
  Improved precision compared to baseline.

---

## Next Steps

- Tune hyperparameters with GridSearchCV  
- Add more models (XGBoost, LSTM, Prophet)  
- Improve feature engineering with technical indicators  
- Export trained models with `joblib` or `pickle`
