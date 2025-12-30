#!/usr/bin/env python3
"""
Stock Price Prediction Project

A comprehensive machine learning project for predicting stock prices using
traditional ML algorithms and deep learning models.

Author: Stock Price Prediction Team
Date: 2024
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import yfinance as yf

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb

# Deep Learning Libraries (optional)
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

class StockPricePredictor:
    """
    A comprehensive stock price prediction system using multiple ML approaches.
    """
    
    def __init__(self, ticker='AAPL', start_date='2015-01-01'):
        """
        Initialize the StockPricePredictor.
        
        Args:
            ticker (str): Stock ticker symbol (default: 'AAPL')
            start_date (str): Start date for data collection (default: '2015-01-01')
        """
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        self.data = None
        self.processed_data = None
        self.scaler = MinMaxScaler()
        self.models = {}
        self.predictions = {}
        self.model_scores = {}
        
        # Create data directory if it doesn't exist
        os.makedirs('data', exist_ok=True)
        
    def fetch_stock_data(self):
        """
        Fetch historical stock data using yfinance and save to CSV.
        
        Returns:
            pd.DataFrame: Raw stock data
        """
        print(f"Fetching stock data for {self.ticker} from {self.start_date} to {self.end_date}...")
        
        try:
            stock = yf.Ticker(self.ticker)
            self.data = stock.history(start=self.start_date, end=self.end_date)
            
            if self.data.empty:
                raise ValueError(f"No data found for ticker {self.ticker}")
            
            # Save to CSV
            csv_path = f'data/{self.ticker.lower()}.csv'
            self.data.to_csv(csv_path)
            print(f"Data saved to {csv_path}")
            
            return self.data
            
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    def explore_data(self):
        """
        Explore and display basic statistics of the stock data.
        """
        print("\n" + "="*50)
        print("DATA EXPLORATION")
        print("="*50)
        
        print(f"\nDataset Shape: {self.data.shape}")
        print(f"Date Range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
        
        print("\nFirst 5 rows:")
        print(self.data.head())
        
        print("\nDataset Statistics:")
        print(self.data.describe())
        
        print("\nMissing Values:")
        print(self.data.isnull().sum())
        
        # Handle missing values
        if self.data.isnull().sum().sum() > 0:
            print("\nFilling missing values with forward fill...")
            self.data.fillna(method='ffill', inplace=True)
    
    def calculate_technical_indicators(self, data):
        """
        Calculate technical indicators for the stock data.
        
        Args:
            data (pd.DataFrame): Stock data
            
        Returns:
            pd.DataFrame: Data with technical indicators
        """
        df = data.copy()
        
        # Moving Averages
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        df['MA_200'] = df['Close'].rolling(window=200).mean()
        
        # Daily Returns
        df['Daily_Return'] = df['Close'].pct_change()
        
        # RSI (Relative Strength Index)
        def calculate_rsi(prices, window=14):
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            return rsi
        
        df['RSI'] = calculate_rsi(df['Close'])
        
        # MACD (Moving Average Convergence Divergence)
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        return df
    
    def create_features(self):
        """
        Create feature engineering for machine learning models.
        
        Returns:
            pd.DataFrame: Processed data with features
        """
        print("\n" + "="*50)
        print("FEATURE ENGINEERING")
        print("="*50)
        
        # Calculate technical indicators
        df = self.calculate_technical_indicators(self.data)
        
        # Lag features
        df['Prev_Close'] = df['Close'].shift(1)
        df['MA_3'] = df['Close'].rolling(window=3).mean()
        df['MA_7'] = df['Close'].rolling(window=7).mean()
        
        # Price momentum features
        df['Price_Change'] = df['Close'] - df['Prev_Close']
        df['Price_Change_Pct'] = df['Price_Change'] / df['Prev_Close'] * 100
        
        # Volatility features
        df['Volatility'] = df['Daily_Return'].rolling(window=20).std()
        
        # Volume features
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # Drop rows with NaN values
        df.dropna(inplace=True)
        
        self.processed_data = df
        print(f"Features created. Dataset shape after processing: {df.shape}")
        
        return df
    
    def visualize_data(self):
        """
        Create comprehensive visualizations of the stock data.
        """
        print("\n" + "="*50)
        print("DATA VISUALIZATION")
        print("="*50)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{self.ticker} Stock Analysis', fontsize=16, fontweight='bold')
        
        # 1. Closing Price with Moving Averages
        axes[0, 0].plot(self.processed_data.index, self.processed_data['Close'], 
                       label='Close Price', linewidth=1)
        axes[0, 0].plot(self.processed_data.index, self.processed_data['MA_50'], 
                       label='50-day MA', alpha=0.7)
        axes[0, 0].plot(self.processed_data.index, self.processed_data['MA_200'], 
                       label='200-day MA', alpha=0.7)
        axes[0, 0].set_title('Stock Price with Moving Averages')
        axes[0, 0].set_ylabel('Price ($)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Daily Returns Distribution
        axes[0, 1].hist(self.processed_data['Daily_Return'].dropna(), bins=50, 
                       alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Daily Returns Distribution')
        axes[0, 1].set_xlabel('Daily Return')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. RSI
        axes[1, 0].plot(self.processed_data.index, self.processed_data['RSI'])
        axes[1, 0].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought')
        axes[1, 0].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold')
        axes[1, 0].set_title('RSI (Relative Strength Index)')
        axes[1, 0].set_ylabel('RSI')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. MACD
        axes[1, 1].plot(self.processed_data.index, self.processed_data['MACD'], 
                       label='MACD', linewidth=1)
        axes[1, 1].plot(self.processed_data.index, self.processed_data['MACD_Signal'], 
                       label='Signal', linewidth=1)
        axes[1, 1].set_title('MACD')
        axes[1, 1].set_ylabel('MACD')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def prepare_ml_data(self):
        """
        Prepare data for machine learning models.
        
        Returns:
            tuple: X_train, X_test, y_train, y_test
        """
        # Select features for ML models
        feature_columns = ['Open', 'High', 'Low', 'Volume', 'Prev_Close', 'MA_3', 'MA_7',
                          'MA_50', 'RSI', 'MACD', 'MACD_Signal', 'Price_Change_Pct',
                          'Volatility', 'Volume_Ratio']
        
        # Ensure all feature columns exist
        available_features = [col for col in feature_columns if col in self.processed_data.columns]
        
        X = self.processed_data[available_features]
        y = self.processed_data['Close']
        
        # Chronological split (80% train, 20% test)
        split_index = int(len(X) * 0.8)
        X_train = X.iloc[:split_index]
        X_test = X.iloc[split_index:]
        y_train = y.iloc[:split_index]
        y_test = y.iloc[split_index:]
        
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def train_ml_models(self, X_train, X_test, y_train, y_test):
        """
        Train and evaluate traditional machine learning models.
        
        Args:
            X_train, X_test, y_train, y_test: Training and testing data
        """
        print("\n" + "="*50)
        print("TRAINING MACHINE LEARNING MODELS")
        print("="*50)
        
        # 1. Linear Regression
        print("Training Linear Regression...")
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        
        self.models['Linear Regression'] = lr_model
        self.predictions['Linear Regression'] = lr_pred
        
        # 2. Random Forest
        print("Training Random Forest...")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        
        self.models['Random Forest'] = rf_model
        self.predictions['Random Forest'] = rf_pred
        
        # 3. XGBoost
        print("Training XGBoost...")
        xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42)
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        
        self.models['XGBoost'] = xgb_model
        self.predictions['XGBoost'] = xgb_pred
        
        # Calculate and store metrics
        for model_name, predictions in self.predictions.items():
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            mae = mean_absolute_error(y_test, predictions)
            self.model_scores[model_name] = {'RMSE': rmse, 'MAE': mae}
            print(f"{model_name} - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
    def prepare_lstm_data(self, sequence_length=60):
        """
        Prepare data for LSTM model.
        
        Args:
            sequence_length (int): Number of time steps to use for prediction
            
        Returns:
            tuple: X_train, X_test, y_train, y_test for LSTM
        """
        # Use only Close price for LSTM
        close_prices = self.processed_data['Close'].values.reshape(-1, 1)
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(close_prices)
        
        # Create sequences
        X, y = [], []
        for i in range(sequence_length, len(scaled_data)):
            X.append(scaled_data[i-sequence_length:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # Chronological split
        split_index = int(len(X) * 0.8)
        X_train = X[:split_index]
        X_test = X[split_index:]
        y_train = y[:split_index]
        y_test = y[split_index:]
        
        return X_train, X_test, y_train, y_test
    
    def build_lstm_model(self, sequence_length=60):
        """
        Build and compile LSTM model.
        
        Args:
            sequence_length (int): Number of time steps
            
        Returns:
            tf.keras.Model: Compiled LSTM model
        """
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
        return model
    
    def train_lstm_model(self):
        """
        Train LSTM model for stock price prediction.
        """
        if not TENSORFLOW_AVAILABLE:
            print("\n" + "="*50)
            print("USING TRADITIONAL ML MODELS - LSTM Optional")
            print("="*50)
            return None, None
            
        print("\n" + "="*50)
        print("TRAINING LSTM MODEL")
        print("="*50)
        
        # Prepare LSTM data
        X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = self.prepare_lstm_data()
        
        # Build model
        lstm_model = self.build_lstm_model()
        
        print("LSTM Model Architecture:")
        lstm_model.summary()
        
        # Train model
        print("Training LSTM model...")
        history = lstm_model.fit(X_train_lstm, y_train_lstm, 
                                batch_size=32, epochs=50, 
                                validation_split=0.1, verbose=1)
        
        # Make predictions
        lstm_pred_scaled = lstm_model.predict(X_test_lstm)
        lstm_pred = self.scaler.inverse_transform(lstm_pred_scaled)
        y_test_actual = self.scaler.inverse_transform(y_test_lstm.reshape(-1, 1))
        
        # Store results
        self.models['LSTM'] = lstm_model
        self.predictions['LSTM'] = lstm_pred.flatten()
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test_actual, lstm_pred))
        mae = mean_absolute_error(y_test_actual, lstm_pred)
        self.model_scores['LSTM'] = {'RMSE': rmse, 'MAE': mae}
        
        print(f"LSTM - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        
        return lstm_model, history
    
    def plot_model_predictions(self, X_test, y_test):
        """
        Plot predictions vs actual prices for all models.
        
        Args:
            X_test: Test features
            y_test: Test targets
        """
        print("\n" + "="*50)
        print("MODEL PREDICTIONS VISUALIZATION")
        print("="*50)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Predictions vs Actual Prices', fontsize=16, fontweight='bold')
        
        # Get test dates (corresponding to the test set)
        test_dates = self.processed_data.index[int(len(self.processed_data) * 0.8):]
        
        plot_configs = [
            ('Linear Regression', axes[0, 0]),
            ('Random Forest', axes[0, 1]),
            ('XGBoost', axes[1, 0]),
        ]
        
        for model_name, ax in plot_configs:
            if model_name in self.predictions:
                ax.plot(test_dates, y_test.values, label='Actual', linewidth=2, alpha=0.8)
                ax.plot(test_dates, self.predictions[model_name], 
                       label='Predicted', linewidth=2, alpha=0.8)
                ax.set_title(f'{model_name}\nRMSE: {self.model_scores[model_name]["RMSE"]:.2f}')
                ax.set_ylabel('Price ($)')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        # LSTM plot (if available)
        if 'LSTM' in self.predictions:
            # For LSTM, we need to adjust the dates since it uses sequences
            lstm_test_dates = test_dates[60:]  # Adjust for sequence length
            lstm_actual = y_test.values[60:]   # Adjust for sequence length
            lstm_pred = self.predictions['LSTM']
            
            axes[1, 1].plot(lstm_test_dates[:len(lstm_pred)], lstm_actual[:len(lstm_pred)], 
                           label='Actual', linewidth=2, alpha=0.8)
            axes[1, 1].plot(lstm_test_dates[:len(lstm_pred)], lstm_pred, 
                           label='Predicted', linewidth=2, alpha=0.8)
            axes[1, 1].set_title(f'LSTM\nRMSE: {self.model_scores["LSTM"]["RMSE"]:.2f}')
            axes[1, 1].set_ylabel('Price ($)')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def forecast_future(self, days=30):
        """
        Forecast future stock prices using the best available model.
        
        Args:
            days (int): Number of days to forecast
        """
        print(f"\n" + "="*50)
        print(f"FORECASTING NEXT {days} DAYS")
        print("="*50)
        
        if not TENSORFLOW_AVAILABLE:
            print("Using best available model (Linear Regression) for forecasting...")
            return self.forecast_with_linear_regression(days)
            
        if 'LSTM' not in self.models:
            print("LSTM model not available. Using Linear Regression for forecasting...")
            return self.forecast_with_linear_regression(days)
        
        # Get the last 60 days of data for prediction
        last_60_days = self.processed_data['Close'].values[-60:]
        last_60_days_scaled = self.scaler.transform(last_60_days.reshape(-1, 1))
        
        # Generate future predictions
        predictions = []
        current_batch = last_60_days_scaled.reshape((1, 60, 1))
        
        for i in range(days):
            current_pred = self.models['LSTM'].predict(current_batch)[0]
            predictions.append(current_pred)
            current_batch = np.append(current_batch[:,1:,:], 
                                    [[current_pred]], axis=1)
        
        # Inverse transform predictions
        predictions = self.scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
        
        # Create future dates
        last_date = self.processed_data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), 
                                   periods=days, freq='D')
        
        # Plot forecast
        plt.figure(figsize=(12, 8))
        
        # Plot last 100 days of historical data
        historical_data = self.processed_data['Close'].tail(100)
        plt.plot(historical_data.index, historical_data.values, 
                label='Historical Price', linewidth=2, color='blue')
        
        # Plot forecast
        plt.plot(future_dates, predictions, 
                label=f'{days}-Day Forecast', linewidth=2, color='red', marker='o')
        
        # Add a connecting line
        plt.plot([historical_data.index[-1], future_dates[0]], 
                [historical_data.values[-1], predictions[0]], 
                linewidth=2, color='red', linestyle='--', alpha=0.7)
        
        plt.title(f'{self.ticker} Stock Price - {days}-Day Forecast')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('forecast_chart.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Forecast chart saved as 'forecast_chart.png'")
        
        # Print forecast summary
        print(f"\nForecast Summary:")
        print(f"Current Price: ${self.processed_data['Close'].iloc[-1]:.2f}")
        print(f"Predicted Price in {days} days: ${predictions[-1][0]:.2f}")
        print(f"Expected Change: {((predictions[-1][0] / self.processed_data['Close'].iloc[-1]) - 1) * 100:.2f}%")
        
        return predictions, future_dates
    
    def forecast_with_linear_regression(self, days=30):
        """
        Forecast future stock prices using Linear Regression model.
        
        Args:
            days (int): Number of days to forecast
        """
        if 'Linear Regression' not in self.models:
            print("Linear Regression model not available for forecasting.")
            return None
            
        # Get the most recent features for prediction
        feature_columns = ['Open', 'High', 'Low', 'Volume', 'Prev_Close', 'MA_3', 'MA_7',
                          'MA_50', 'RSI', 'MACD', 'MACD_Signal', 'Price_Change_Pct',
                          'Volatility', 'Volume_Ratio']
        available_features = [col for col in feature_columns if col in self.processed_data.columns]
        
        # Get last known values
        last_row = self.processed_data[available_features].iloc[-1:].copy()
        current_price = self.processed_data['Close'].iloc[-1]
        
        predictions = []
        last_date = self.processed_data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), 
                                   periods=days, freq='D')
        
        # Generate predictions iteratively
        for i in range(days):
            # Predict next price
            pred_price = self.models['Linear Regression'].predict(last_row)[0]
            predictions.append(pred_price)
            
            # Update features for next prediction (simplified approach)
            # In practice, you'd update all features based on the new price
            last_row.iloc[0, last_row.columns.get_loc('Prev_Close')] = pred_price
            
        predictions = np.array(predictions)
        
        # Plot forecast
        plt.figure(figsize=(12, 8))
        
        # Plot last 100 days of historical data
        historical_data = self.processed_data['Close'].tail(100)
        plt.plot(historical_data.index, historical_data.values, 
                label='Historical Price', linewidth=2, color='blue')
        
        # Plot forecast
        plt.plot(future_dates, predictions, 
                label=f'{days}-Day Linear Regression Forecast', 
                linewidth=2, color='red', marker='o', markersize=4)
        
        # Add a connecting line
        plt.plot([historical_data.index[-1], future_dates[0]], 
                [historical_data.values[-1], predictions[0]], 
                linewidth=2, color='red', linestyle='--', alpha=0.7)
        
        plt.title(f'{self.ticker} Stock Price - {days}-Day Linear Regression Forecast')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        # Print forecast summary
        print(f"\nForecast Summary (Linear Regression):")
        print(f"Current Price: ${current_price:.2f}")
        print(f"Predicted Price in {days} days: ${predictions[-1]:.2f}")
        print(f"Expected Change: {((predictions[-1] / current_price) - 1) * 100:.2f}%")
        
        # Show trend analysis
        if predictions[-1] > current_price:
            trend = "📈 Upward"
        else:
            trend = "📉 Downward"
        print(f"Overall Trend: {trend}")
        
        return predictions, future_dates
    
    def print_model_comparison(self):
        """
        Print a comparison table of all model performances.
        """
        print("\n" + "="*60)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*60)
        
        print(f"{'Model':<20} {'RMSE':<15} {'MAE':<15}")
        print("-" * 50)
        
        for model_name, scores in self.model_scores.items():
            print(f"{model_name:<20} {scores['RMSE']:<15.4f} {scores['MAE']:<15.4f}")
    
    def run_complete_analysis(self):
        """
        Run the complete stock price prediction analysis.
        """
        print("🚀 STARTING STOCK PRICE PREDICTION ANALYSIS")
        print("=" * 60)
        
        if not TENSORFLOW_AVAILABLE:
            print("📊 Using Traditional ML Models (Linear Regression, Random Forest, XGBoost)")
        else:
            print("🧠 Using Advanced ML Models (Including LSTM Deep Learning)")
        print()
        
        # Step 1: Fetch and explore data
        if self.fetch_stock_data() is None:
            return
        
        self.explore_data()
        
        # Step 2: Feature engineering
        self.create_features()
        
        # Step 3: Data visualization
        self.visualize_data()
        
        # Step 4: Prepare data and train ML models
        X_train, X_test, y_train, y_test = self.prepare_ml_data()
        self.train_ml_models(X_train, X_test, y_train, y_test)
        
        # Step 5: Train LSTM model
        self.train_lstm_model()
        
        # Step 6: Visualize predictions
        self.plot_model_predictions(X_test, y_test)
        
        # Step 7: Model comparison
        self.print_model_comparison()
        
        # Step 8: Future forecasting
        self.forecast_future(days=30)
        
        print("\n🎉 ANALYSIS COMPLETE!")
        print("Check the generated plots and model performance metrics above.")


def main():
    """
    Main function to run the stock price prediction analysis.
    """
    # Initialize the predictor
    ticker = 'AAPL'  # Change this to analyze different stocks
    predictor = StockPricePredictor(ticker=ticker)
    
    # Run complete analysis
    predictor.run_complete_analysis()


if __name__ == "__main__":
    main()
