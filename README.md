# Stock Price Prediction Project

A comprehensive machine learning project for predicting stock prices using traditional ML algorithms and deep learning models.

## 🚀 Project Overview

This project implements multiple approaches to stock price prediction:
- **Traditional Machine Learning**: Linear Regression, Random Forest, XGBoost
- **Deep Learning**: LSTM (Long Short-Term Memory) neural networks
- **Technical Analysis**: RSI, MACD, Moving Averages
- **Feature Engineering**: Lag features, rolling statistics
- **Forecasting**: 30-day price predictions

## 📊 Features

### Data Collection & Processing
- Fetches historical stock data using Yahoo Finance API
- Automated data cleaning and preprocessing
- Chronological train/test splitting (80/20)

### Technical Indicators
- **Moving Averages**: 50-day and 200-day simple moving averages
- **RSI (Relative Strength Index)**: Momentum oscillator
- **MACD**: Moving Average Convergence Divergence
- **Lag Features**: Previous day's close, 3-day and 7-day averages

### Machine Learning Models
1. **Linear Regression**: Baseline linear model
2. **Random Forest**: Ensemble method with decision trees
3. **XGBoost**: Gradient boosting framework
4. **LSTM Neural Network**: Deep learning for sequential data

### Visualization
- Historical price charts with moving averages
- Daily returns distribution
- Model performance comparisons
- Prediction vs actual price plots
- 30-day forecast visualization

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd StockPricePrediction
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃‍♂️ Usage

### Basic Usage
Run the complete analysis pipeline:
```bash
python main.py
```

### Custom Stock Analysis
To analyze a different stock, modify the ticker symbol in `main.py`:
```python
ticker = 'AAPL'  # Change to your desired stock symbol
```

### Output Files
The script generates:
- `data/{ticker}.csv`: Historical stock data
- Various matplotlib plots for analysis and predictions

## 📈 Dataset

**Source**: Yahoo Finance via `yfinance` library

**Data Period**: 2015-01-01 to current date

**Features**:
- Open, High, Low, Close prices
- Volume
- Adjusted Close price

**Engineered Features**:
- Previous day's closing price
- 3-day and 7-day rolling averages
- RSI (14-day)
- MACD and MACD Signal
- Daily returns

## 🎯 Model Performance

The project evaluates models using:
- **RMSE (Root Mean Square Error)**: Measures prediction accuracy
- **MAE (Mean Absolute Error)**: Average absolute prediction error

Models are compared on the same test dataset for fair evaluation.

## 📊 Example Outputs

### 1. Price History with Moving Averages
*[Placeholder for closing price chart with 50-day and 200-day moving averages]*

### 2. Daily Returns Distribution
*[Placeholder for histogram showing distribution of daily returns]*

### 3. Model Predictions Comparison
*[Placeholder for chart comparing actual vs predicted prices for all models]*

### 4. LSTM 30-Day Forecast
*[Placeholder for forecast chart showing 30-day predictions]*

## 🔧 Technical Details

### Data Preprocessing
- MinMaxScaler normalization for LSTM
- Handling missing values
- Feature scaling and transformation

### LSTM Architecture
- Input layer with sequence length of 60 days
- Two LSTM layers with 50 neurons each
- Dropout layers (0.2) for regularization
- Dense output layer

### Feature Engineering
```python
# Lag features
data['prev_close'] = data['Close'].shift(1)
data['ma_3'] = data['Close'].rolling(window=3).mean()
data['ma_7'] = data['Close'].rolling(window=7).mean()

# Technical indicators
data['rsi'] = calculate_rsi(data['Close'])
data['macd'], data['macd_signal'] = calculate_macd(data['Close'])
```

## 📋 Requirements

- Python 3.8+
- See `requirements.txt` for detailed package dependencies

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This project is for educational purposes only. Stock price predictions are inherently uncertain and should not be used as the sole basis for investment decisions. Always conduct thorough research and consider consulting with financial advisors before making investment choices.

## 🙏 Acknowledgments

- Yahoo Finance for providing historical stock data
- TensorFlow/Keras for deep learning capabilities
- Scikit-learn for machine learning algorithms
- The open-source community for the excellent libraries used in this project