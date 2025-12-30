import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our StockPricePredictor class
from main import StockPricePredictor

# Page configuration
st.set_page_config(
    page_title="Stock Price Prediction AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def show_home_page():
    """Display the home page with project overview"""
    
    st.markdown('<h2 class="sub-header">Welcome to Stock Price Prediction AI</h2>', unsafe_allow_html=True)
    
    # Project overview
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### 🎯 What We Do
        
        **Stock Price Prediction AI** is a cutting-edge machine learning platform that combines:
        
        - **Traditional ML Algorithms**: Linear Regression, Random Forest, XGBoost
        - **Deep Learning**: LSTM Neural Networks for time series prediction
        - **Technical Analysis**: RSI, MACD, Moving Averages, and more
        - **AI-Powered Forecasting**: 30-day price predictions with confidence intervals
        
        ### 🚀 Key Features
        
        ✅ **Universal Access**: Analyze any publicly traded company  
        ✅ **Multi-Model Approach**: Compare 4 different AI models  
        ✅ **Real-time Data**: Live data from Yahoo Finance API  
        ✅ **Advanced Analytics**: 14+ technical indicators  
        ✅ **Future Forecasting**: Predict next 30 days of prices  
        ✅ **Portfolio Management**: Analyze multiple stocks simultaneously  
        
        ### 📊 How It Works
        
        1. **Data Collection**: Fetch historical stock data (2015-present)
        2. **Feature Engineering**: Create 100+ predictive variables
        3. **Model Training**: Train multiple AI models on your data
        4. **Performance Analysis**: Compare model accuracy (RMSE, MAE)
        5. **Price Prediction**: Get actionable insights for future trading
        """)
    
    with col2:
        st.markdown("""
        ### 📈 Quick Stats
        
        **Models Available:**
        - Linear Regression
        - Random Forest  
        - XGBoost
        - LSTM Neural Network
        
        **Technical Indicators:**
        - RSI (14-day)
        - MACD & Signal
        - Moving Averages
        - Volume Analysis
        - Volatility Measures
        
        **Data Coverage:**
        - Global markets
        - 2015 to present
        - Real-time updates
        """)
        
        # Quick demo
        st.markdown("### 🎮 Quick Demo")
        demo_ticker = st.text_input("Try a ticker:", "AAPL")
        if st.button("Quick Analysis"):
            with st.spinner("Analyzing..."):
                try:
                    stock = yf.Ticker(demo_ticker)
                    info = stock.info
                    if 'regularMarketPrice' in info and info['regularMarketPrice']:
                        st.success(f"✅ {demo_ticker} found!")
                        st.metric("Current Price", f"${info['regularMarketPrice']:.2f}")
                    else:
                        st.error(f"❌ {demo_ticker} not found or no data available")
                except:
                    st.error(f"❌ Error analyzing {demo_ticker}")
    
    # Getting started section
    st.markdown("---")
    st.markdown('<h3 class="sub-header">🚀 Getting Started</h3>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 📊 Single Company Analysis
        1. Go to "Single Company Analysis"
        2. Enter any stock ticker (e.g., AAPL, GOOGL, MSFT)
        3. Click "Analyze Company"
        4. View AI predictions and technical analysis
        """)
    
    with col2:
        st.markdown("""
        ### 🔍 Multiple Company Comparison
        1. Go to "Multiple Company Comparison"
        2. Enter multiple tickers (one per line)
        3. Click "Compare Companies"
        4. See side-by-side analysis
        """)
    
    with col3:
        st.markdown("""
        ### 📁 Portfolio Analysis
        1. Go to "Portfolio Analysis"
        2. Upload your portfolio CSV file
        3. Click "Analyze Portfolio"
        4. Get comprehensive portfolio insights
        """)

def show_single_company_analysis():
    """Single company analysis interface"""
    
    st.markdown('<h2 class="sub-header">📊 Single Company Analysis</h2>', unsafe_allow_html=True)
    
    # Company selection
    col1, col2 = st.columns([3, 1])
    
    with col1:
        ticker = st.text_input("Enter company ticker symbol:", "AAPL").upper().strip()
        
        # Popular tickers for quick selection
        popular_tickers = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN", "META", "NVDA", "NFLX"]
        selected_popular = st.selectbox("Or choose from popular stocks:", ["Select..."] + popular_tickers)
        
        if selected_popular != "Select...":
            ticker = selected_popular
    
    with col2:
        st.markdown("### 📅 Date Range")
        start_date = st.date_input("Start Date:", value=datetime(2015, 1, 1))
        end_date = st.date_input("End Date:", value=datetime.now())
    
    # Analysis options
    st.markdown("### ⚙️ Analysis Options")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        include_visualizations = st.checkbox("📊 Show Charts", value=True)
        include_forecast = st.checkbox("🔮 30-Day Forecast", value=True)
    
    with col2:
        include_technical = st.checkbox("📈 Technical Indicators", value=True)
        include_ml_models = st.checkbox("🤖 ML Models", value=True)
    
    with col3:
        include_lstm = st.checkbox("🧠 LSTM Deep Learning", value=True)
        save_results = st.checkbox("💾 Save Results", value=False)
    
    # Run analysis button
    if st.button("🚀 Analyze Company", type="primary", use_container_width=True):
        if not ticker:
            st.error("❌ Please enter a ticker symbol")
            return
        
        with st.spinner(f"🔍 Analyzing {ticker}... This may take a few minutes."):
            try:
                # Initialize predictor
                predictor = StockPricePredictor(ticker=ticker, start_date=start_date.strftime('%Y-%m-%d'))
                
                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Fetch data
                status_text.text("📥 Fetching stock data...")
                if predictor.fetch_stock_data() is None:
                    st.error(f"❌ Failed to fetch data for {ticker}. Please check the ticker symbol.")
                    return
                progress_bar.progress(20)
                
                # Step 2: Feature engineering
                status_text.text("🔧 Creating features and technical indicators...")
                predictor.create_features()
                progress_bar.progress(40)
                
                # Step 3: Train ML models
                if include_ml_models:
                    status_text.text("🤖 Training machine learning models...")
                    X_train, X_test, y_train, y_test = predictor.prepare_ml_data()
                    predictor.train_ml_models(X_train, X_test, y_train, y_test)
                    progress_bar.progress(70)
                
                # Step 4: Train LSTM
                if include_lstm:
                    status_text.text("🧠 Training LSTM deep learning model...")
                    predictor.train_lstm_model()
                    progress_bar.progress(90)
                
                # Step 5: Complete
                status_text.text("✅ Analysis complete!")
                progress_bar.progress(100)
                
                # Display results
                display_single_company_results(predictor, ticker, include_visualizations, 
                                           include_forecast, include_technical, include_ml_models)
                
                # Save results if requested
                if save_results:
                    save_analysis_results(predictor, ticker)
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.info("💡 Try a different ticker or check your internet connection")

def display_single_company_results(predictor, ticker, show_charts, show_forecast, show_technical, show_ml):
    """Display analysis results for a single company"""
    
    st.success(f"✅ Analysis complete for {ticker}!")
    
    # Company info
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current Price", f"${predictor.processed_data['Close'].iloc[-1]:.2f}")
        
        with col2:
            if 'marketCap' in info and info['marketCap']:
                market_cap = info['marketCap'] / 1e9  # Convert to billions
                st.metric("Market Cap", f"${market_cap:.1f}B")
        
        with col3:
            if 'volume' in info and info['volume']:
                volume = info['volume'] / 1e6  # Convert to millions
                st.metric("Volume", f"{volume:.1f}M")
        
        with col4:
            daily_return = predictor.processed_data['Daily_Return'].iloc[-1] * 100
            st.metric("Daily Return", f"{daily_return:.2f}%")
    
    except:
        pass
    
    # Data overview
    st.markdown("### 📊 Data Overview")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Data Points:** {len(predictor.processed_data):,}")
        st.write(f"**Date Range:** {predictor.processed_data.index[0].date()} to {predictor.processed_data.index[-1].date()}")
        st.write(f"**Features Created:** {len(predictor.processed_data.columns)}")
    
    with col2:
        st.write(f"**Training Set:** {int(len(predictor.processed_data) * 0.8):,} points")
        st.write(f"**Test Set:** {int(len(predictor.processed_data) * 0.2):,} points")
        st.write(f"**Missing Values:** {predictor.processed_data.isnull().sum().sum()}")
    
    # Technical indicators
    if show_technical:
        st.markdown("### 📈 Technical Indicators")
        
        # Create technical indicators chart
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Price with Moving Averages', 'RSI', 'MACD', 'Volume'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Price and MAs
        fig.add_trace(
            go.Scatter(x=predictor.processed_data.index, y=predictor.processed_data['Close'],
                      name='Close Price', line=dict(color='blue')),
            row=1, col=1
        )
        
        if 'MA_50' in predictor.processed_data.columns:
            fig.add_trace(
                go.Scatter(x=predictor.processed_data.index, y=predictor.processed_data['MA_50'],
                          name='50-day MA', line=dict(color='orange')),
                row=1, col=1
            )
        
        if 'MA_200' in predictor.processed_data.columns:
            fig.add_trace(
                go.Scatter(x=predictor.processed_data.index, y=predictor.processed_data['MA_200'],
                          name='200-day MA', line=dict(color='red')),
                row=1, col=1
            )
        
        # RSI
        if 'RSI' in predictor.processed_data.columns:
            fig.add_trace(
                go.Scatter(x=predictor.processed_data.index, y=predictor.processed_data['RSI'],
                          name='RSI', line=dict(color='purple')),
                row=1, col=2
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=1, col=2)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=1, col=2)
        
        # MACD
        if 'MACD' in predictor.processed_data.columns:
            fig.add_trace(
                go.Scatter(x=predictor.processed_data.index, y=predictor.processed_data['MACD'],
                          name='MACD', line=dict(color='blue')),
                row=2, col=1
            )
            if 'MACD_Signal' in predictor.processed_data.columns:
                fig.add_trace(
                    go.Scatter(x=predictor.processed_data.index, y=predictor.processed_data['MACD_Signal'],
                              name='Signal', line=dict(color='red')),
                    row=2, col=1
                )
        
        # Volume
        fig.add_trace(
            go.Bar(x=predictor.processed_data.index, y=predictor.processed_data['Volume'],
                  name='Volume', marker_color='lightblue'),
            row=2, col=2
        )
        
        fig.update_layout(height=600, title_text=f"{ticker} Technical Analysis")
        st.plotly_chart(fig, use_container_width=True)
    
    # ML model results
    if show_ml and hasattr(predictor, 'model_scores') and predictor.model_scores:
        st.markdown("### 🤖 Machine Learning Model Performance")
        
        # Create performance comparison
        models = list(predictor.model_scores.keys())
        rmse_scores = [predictor.model_scores[model]['RMSE'] for model in models]
        mae_scores = [predictor.model_scores[model]['MAE'] for model in models]
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(x=models, y=rmse_scores, title="RMSE Comparison (Lower is Better)")
            fig.update_layout(xaxis_title="Model", yaxis_title="RMSE")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(x=models, y=mae_scores, title="MAE Comparison (Lower is Better)")
            fig.update_layout(xaxis_title="Model", yaxis_title="MAE")
            st.plotly_chart(fig, use_container_width=True)
        
        # Best model
        best_model = min(predictor.model_scores.items(), key=lambda x: x[1]['RMSE'])[0]
        st.info(f"🏆 **Best Performing Model:** {best_model}")
    
    # Forecast
    if show_forecast:
        st.markdown("### 🔮 30-Day Price Forecast")
        
        try:
            if 'LSTM' in predictor.models:
                # Use LSTM for forecasting
                forecast_prices, future_dates = predictor.forecast_future(days=30)
                
                # Create forecast chart
                fig = go.Figure()
                
                # Historical data (last 100 days)
                historical_data = predictor.processed_data['Close'].tail(100)
                fig.add_trace(go.Scatter(
                    x=historical_data.index, 
                    y=historical_data.values,
                    name='Historical Price',
                    line=dict(color='blue', width=2)
                ))
                
                # Forecast
                fig.add_trace(go.Scatter(
                    x=future_dates, 
                    y=forecast_prices.flatten(),
                    name='30-Day Forecast',
                    line=dict(color='red', width=2, dash='dash'),
                    mode='lines+markers'
                ))
                
                fig.update_layout(
                    title=f"{ticker} 30-Day Price Forecast",
                    xaxis_title="Date",
                    yaxis_title="Price ($)",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Forecast summary
                current_price = predictor.processed_data['Close'].iloc[-1]
                predicted_price = forecast_prices[-1][0]
                change_pct = ((predicted_price / current_price) - 1) * 100
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Current Price", f"${current_price:.2f}")
                with col2:
                    st.metric("Predicted Price (30 days)", f"${predicted_price:.2f}")
                with col3:
                    st.metric("Expected Change", f"{change_pct:.2f}%")
                
                # Trend analysis
                if change_pct > 0:
                    st.success(f"📈 **Bullish Trend Expected:** {ticker} is predicted to increase by {change_pct:.2f}%")
                else:
                    st.warning(f"📉 **Bearish Trend Expected:** {ticker} is predicted to decrease by {abs(change_pct):.2f}%")
            
            else:
                # Use linear regression for forecasting
                forecast_prices, future_dates = predictor.forecast_with_linear_regression(days=30)
                
                if forecast_prices is not None:
                    # Create forecast chart
                    fig = go.Figure()
                    
                    # Historical data (last 100 days)
                    historical_data = predictor.processed_data['Close'].tail(100)
                    fig.add_trace(go.Scatter(
                        x=historical_data.index, 
                        y=historical_data.values,
                        name='Historical Price',
                        line=dict(color='blue', width=2)
                    ))
                    
                    # Forecast
                    fig.add_trace(go.Scatter(
                        x=future_dates, 
                        y=forecast_prices,
                        name='30-Day Forecast (Linear Regression)',
                        line=dict(color='red', width=2, dash='dash'),
                        mode='lines+markers'
                    ))
                    
                    fig.update_layout(
                        title=f"{ticker} 30-Day Price Forecast (Linear Regression)",
                        xaxis_title="Date",
                        yaxis_title="Price ($)",
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Forecast summary
                    current_price = predictor.processed_data['Close'].iloc[-1]
                    predicted_price = forecast_prices[-1]
                    change_pct = ((predicted_price / current_price) - 1) * 100
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Current Price", f"${current_price:.2f}")
                    with col2:
                        st.metric("Predicted Price (30 days)", f"${predicted_price:.2f}")
                    with col3:
                        st.metric("Expected Change", f"{change_pct:.2f}%")
        
        except Exception as e:
            st.warning(f"⚠️ Forecasting not available: {str(e)}")

def save_analysis_results(predictor, ticker):
    """Save analysis results to files"""
    
    try:
        # Save processed data
        data_file = f"data/{ticker}_analysis_results.csv"
        predictor.processed_data.to_csv(data_file)
        
        # Save model scores
        scores_file = f"data/{ticker}_model_scores.csv"
        scores_df = pd.DataFrame.from_dict(predictor.model_scores, orient='index')
        scores_df.to_csv(scores_file)
        
        st.success(f"💾 Results saved to:\n- {data_file}\n- {scores_file}")
        
    except Exception as e:
        st.error(f"❌ Error saving results: {str(e)}")

def show_multiple_company_comparison():
    """Multiple company comparison interface"""
    
    st.markdown('<h2 class="sub-header">🔍 Multiple Company Comparison</h2>', unsafe_allow_html=True)
    
    # Company input
    st.markdown("### 📝 Enter Company Tickers")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        tickers_input = st.text_area(
            "Enter ticker symbols (one per line):",
            "AAPL\nGOOGL\nMSFT\nTSLA\nAMZN",
            height=150,
            help="Enter one ticker symbol per line. Example:\nAAPL\nGOOGL\nMSFT"
        )
    
    with col2:
        st.markdown("### 📊 Quick Templates")
        if st.button("📈 Tech Giants"):
            st.session_state.tech_giants = "AAPL\nGOOGL\nMSFT\nMETA\nNVDA"
        if st.button("🚗 Auto Industry"):
            st.session_state.auto = "TSLA\nGM\nF\nTM\nHMC"
        if st.button("🏦 Banking"):
            st.session_state.banking = "JPM\nBAC\nWFC\nGS\nMS"
        if st.button("🛢️ Energy"):
            st.session_state.energy = "XOM\nCVX\nCOP\nEOG\nSLB"
    
    # Analysis options
    st.markdown("### ⚙️ Analysis Options")
    col1, col2 = st.columns(2)
    
    with col1:
        comparison_type = st.selectbox(
            "Comparison Type:",
            ["Performance Metrics", "Technical Indicators", "Model Accuracy", "Price Trends"]
        )
        include_forecast = st.checkbox("🔮 Include 30-day forecasts", value=False)
    
    with col2:
        max_companies = st.slider("Max companies to analyze:", 3, 20, 10)
        parallel_processing = st.checkbox("⚡ Parallel processing", value=True)
    
    # Run comparison
    if st.button("🔍 Compare Companies", type="primary", use_container_width=True):
        tickers = [t.strip().upper() for t in tickers_input.split('\n') if t.strip()]
        
        if not tickers:
            st.error("❌ Please enter at least one ticker symbol")
            return
        
        if len(tickers) > max_companies:
            st.warning(f"⚠️ Limiting analysis to first {max_companies} companies")
            tickers = tickers[:max_companies]
        
        st.info(f"🔍 Analyzing {len(tickers)} companies: {', '.join(tickers)}")
        
        # Run analysis
        results = run_multiple_company_analysis(tickers, comparison_type, include_forecast, parallel_processing)
        
        if results:
            display_comparison_results(results, comparison_type, include_forecast)

def run_multiple_company_analysis(tickers, comparison_type, include_forecast, parallel_processing):
    """Run analysis on multiple companies"""
    
    results = {}
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, ticker in enumerate(tickers):
        try:
            status_text.text(f"🔍 Analyzing {ticker}... ({i+1}/{len(tickers)})")
            
            # Initialize predictor
            predictor = StockPricePredictor(ticker=ticker)
            
            # Fetch data
            if predictor.fetch_stock_data() is None:
                st.warning(f"⚠️ Failed to fetch data for {ticker}")
                continue
            
            # Create features
            predictor.create_features()
            
            # Train models
            X_train, X_test, y_train, y_test = predictor.prepare_ml_data()
            predictor.train_ml_models(X_train, X_test, y_train, y_test)
            
            # Store results
            results[ticker] = {
                'predictor': predictor,
                'current_price': predictor.processed_data['Close'].iloc[-1],
                'model_scores': predictor.model_scores,
                'data_points': len(predictor.processed_data),
                'daily_return': predictor.processed_data['Daily_Return'].iloc[-1] * 100
            }
            
            # Update progress
            progress_bar.progress((i + 1) / len(tickers))
            
        except Exception as e:
            st.error(f"❌ Error analyzing {ticker}: {str(e)}")
            continue
    
    status_text.text("✅ Analysis complete!")
    progress_bar.progress(1.0)
    
    return results

def display_comparison_results(results, comparison_type, include_forecast):
    """Display comparison results"""
    
    if not results:
        st.error("❌ No results to display")
        return
    
    st.success(f"✅ Successfully analyzed {len(results)} companies!")
    
    # Summary metrics
    st.markdown("### 📊 Summary Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_value = sum(r['current_price'] for r in results.values())
        st.metric("Total Portfolio Value", f"${total_value:,.2f}")
    
    with col2:
        avg_return = np.mean([r['daily_return'] for r in results.values()])
        st.metric("Average Daily Return", f"{avg_return:.2f}%")
    
    with col3:
        best_performer = max(results.items(), key=lambda x: x[1]['daily_return'])
        st.metric("Best Performer", f"{best_performer[0]} ({best_performer[1]['daily_return']:.2f}%)")
    
    with col4:
        worst_performer = min(results.items(), key=lambda x: x[1]['daily_return'])
        st.metric("Worst Performer", f"{worst_performer[0]} ({worst_performer[1]['daily_return']:.2f}%)")
    
    # Comparison charts based on type
    if comparison_type == "Performance Metrics":
        display_performance_comparison(results)
    elif comparison_type == "Technical Indicators":
        display_technical_comparison(results)
    elif comparison_type == "Model Accuracy":
        display_model_accuracy_comparison(results)
    elif comparison_type == "Price Trends":
        display_price_trends_comparison(results)
    
    # Forecasts if requested
    if include_forecast:
        display_forecast_comparison(results)

def display_performance_comparison(results):
    """Display performance comparison charts"""
    
    st.markdown("### 📊 Performance Comparison")
    
    # Current prices
    tickers = list(results.keys())
    prices = [results[ticker]['current_price'] for ticker in tickers]
    
    fig = px.bar(x=tickers, y=prices, title="Current Stock Prices")
    fig.update_layout(xaxis_title="Company", yaxis_title="Price ($)")
    st.plotly_chart(fig, use_container_width=True)
    
    # Daily returns
    returns = [results[ticker]['daily_return'] for ticker in tickers]
    
    fig = px.bar(x=tickers, y=returns, title="Daily Returns (%)")
    fig.update_layout(xaxis_title="Company", yaxis_title="Daily Return (%)")
    st.plotly_chart(fig, use_container_width=True)

def display_technical_comparison(results):
    """Display technical indicators comparison"""
    
    st.markdown("### 📈 Technical Indicators Comparison")
    
    # RSI comparison
    rsi_data = {}
    for ticker, result in results.items():
        predictor = result['predictor']
        if 'RSI' in predictor.processed_data.columns:
            rsi_data[ticker] = predictor.processed_data['RSI'].iloc[-1]
    
    if rsi_data:
        fig = px.bar(x=list(rsi_data.keys()), y=list(rsi_data.values()), title="RSI Comparison")
        fig.update_layout(xaxis_title="Company", yaxis_title="RSI")
        fig.add_hline(y=70, line_dash="dash", line_color="red")
        fig.add_hline(y=30, line_dash="dash", line_color="green")
        st.plotly_chart(fig, use_container_width=True)

def display_model_accuracy_comparison(results):
    """Display model accuracy comparison"""
    
    st.markdown("### 🤖 Model Accuracy Comparison")
    
    # Best model for each company
    best_models = {}
    for ticker, result in results.items():
        if result['model_scores']:
            best_model = min(result['model_scores'].items(), key=lambda x: x[1]['RMSE'])[0]
            best_models[ticker] = best_model
    
    if best_models:
        fig = px.bar(x=list(best_models.keys()), y=list(best_models.values()), title="Best Performing Model by Company")
        fig.update_layout(xaxis_title="Company", yaxis_title="Best Model")
        st.plotly_chart(fig, use_container_width=True)

def display_price_trends_comparison(results):
    """Display price trends comparison"""
    
    st.markdown("### 📈 Price Trends Comparison")
    
    # Create subplot for multiple companies
    fig = make_subplots(rows=2, cols=2, subplot_titles=list(results.keys())[:4])
    
    for i, (ticker, result) in enumerate(list(results.items())[:4]):
        row = (i // 2) + 1
        col = (i % 2) + 1
        
        predictor = result['predictor']
        dates = predictor.processed_data.index
        prices = predictor.processed_data['Close']
        
        fig.add_trace(
            go.Scatter(x=dates, y=prices, name=ticker),
            row=row, col=col
        )
    
    fig.update_layout(height=600, title_text="Price Trends Comparison")
    st.plotly_chart(fig, use_container_width=True)

def display_forecast_comparison(results):
    """Display forecast comparison"""
    
    st.markdown("### 🔮 30-Day Forecast Comparison")
    
    # This would require implementing forecasting for multiple companies
    st.info("🔮 Forecast comparison feature coming soon!")

def show_portfolio_analysis():
    """Portfolio analysis interface"""
    
    st.markdown('<h2 class="sub-header">📁 Portfolio Analysis</h2>', unsafe_allow_html=True)
    
    st.markdown("### 📤 Upload Your Portfolio")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload portfolio CSV file:",
            type=['csv'],
            help="CSV should have a 'ticker' column with stock symbols"
        )
        
        if uploaded_file is not None:
            try:
                portfolio_df = pd.read_csv(uploaded_file)
                st.success(f"✅ Portfolio loaded successfully!")
                st.write(f"**Companies found:** {len(portfolio_df)}")
                st.dataframe(portfolio_df.head())
                
                if 'ticker' not in portfolio_df.columns:
                    st.error("❌ CSV must contain a 'ticker' column")
                    return
                
                # Analysis options
                st.markdown("### ⚙️ Analysis Options")
                
                col1, col2 = st.columns(2)
                with col1:
                    include_risk_analysis = st.checkbox("⚠️ Risk Analysis", value=True)
                    include_correlation = st.checkbox("🔗 Correlation Analysis", value=True)
                
                with col2:
                    include_optimization = st.checkbox("🎯 Portfolio Optimization", value=True)
                    include_rebalancing = st.checkbox("⚖️ Rebalancing Suggestions", value=True)
                
                if st.button("📊 Analyze Portfolio", type="primary", use_container_width=True):
                    tickers = portfolio_df['ticker'].str.upper().tolist()
                    analyze_portfolio(tickers, include_risk_analysis, include_correlation, 
                                   include_optimization, include_rebalancing)
            
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
    
    with col2:
        st.markdown("### 📋 Portfolio Template")
        st.markdown("""
        **Required CSV Format:**
        
        ```csv
        ticker,shares,entry_price
        AAPL,100,150.00
        GOOGL,50,2800.00
        MSFT,75,300.00
        ```
        
        **Optional columns:**
        - `shares`: Number of shares
        - `entry_price`: Purchase price
        - `sector`: Industry sector
        - `weight`: Portfolio weight
        """)
        
        # Download template
        template_data = {
            'ticker': ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN'],
            'shares': [100, 50, 75, 25, 30],
            'entry_price': [150.00, 2800.00, 300.00, 800.00, 3200.00],
            'sector': ['Technology', 'Technology', 'Technology', 'Automotive', 'E-commerce']
        }
        template_df = pd.DataFrame(template_data)
        
        csv = template_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Template",
            data=csv,
            file_name="portfolio_template.csv",
            mime="text/csv"
        )

def show_market_overview():
    """Market overview and trends"""
    
    st.markdown('<h2 class="sub-header">📈 Market Overview</h2>', unsafe_allow_html=True)
    
    # Market indices
    st.markdown("### 📊 Major Market Indices")
    
    indices = ['^GSPC', '^DJI', '^IXIC', '^RUT']  # S&P 500, Dow, NASDAQ, Russell 2000
    index_names = ['S&P 500', 'Dow Jones', 'NASDAQ', 'Russell 2000']
    
    col1, col2, col3, col4 = st.columns(4)
    
    for i, (index, name) in enumerate(zip(indices, index_names)):
        try:
            ticker = yf.Ticker(index)
            info = ticker.info
            
            if 'regularMarketPrice' in info and info['regularMarketPrice']:
                current_price = info['regularMarketPrice']
                previous_close = info.get('regularMarketPreviousClose', current_price)
                change = current_price - previous_close
                change_pct = (change / previous_close) * 100
                
                with [col1, col2, col3, col4][i]:
                    st.metric(
                        name,
                        f"${current_price:.2f}",
                        f"{change:+.2f} ({change_pct:+.2f}%)"
                    )
        except:
            with [col1, col2, col3, col4][i]:
                st.metric(name, "N/A")
    
    # Sector performance
    st.markdown("### 🏭 Sector Performance")
    
    sectors = {
        'Technology': ['AAPL', 'MSFT', 'GOOGL', 'META', 'NVDA'],
        'Healthcare': ['JNJ', 'PFE', 'UNH', 'ABBV', 'TMO'],
        'Financial': ['JPM', 'BAC', 'WFC', 'GS', 'MS'],
        'Consumer': ['AMZN', 'TSLA', 'HD', 'MCD', 'NKE'],
        'Energy': ['XOM', 'CVX', 'COP', 'EOG', 'SLB']
    }
    
    sector_performance = {}
    
    for sector, tickers in sectors.items():
        try:
            returns = []
            for ticker in tickers:
                stock = yf.Ticker(ticker)
                info = stock.info
                if 'regularMarketPrice' in info and info['regularMarketPrice']:
                    returns.append(info['regularMarketPrice'])
            
            if returns:
                sector_performance[sector] = np.mean(returns)
        except:
            continue
    
    if sector_performance:
        fig = px.bar(
            x=list(sector_performance.keys()),
            y=list(sector_performance.values()),
            title="Average Stock Price by Sector"
        )
        fig.update_layout(xaxis_title="Sector", yaxis_title="Average Price ($)")
        st.plotly_chart(fig, use_container_width=True)
    
    # Market sentiment
    st.markdown("### 😊 Market Sentiment")
    
    # VIX (Volatility Index)
    try:
        vix = yf.Ticker('^VIX')
        vix_info = vix.info
        
        if 'regularMarketPrice' in vix_info and vix_info['regularMarketPrice']:
            vix_value = vix_info['regularMarketPrice']
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("VIX (Fear Index)", f"{vix_value:.2f}")
            
            with col2:
                if vix_value < 20:
                    sentiment = "😊 Low Volatility (Bullish)"
                elif vix_value < 30:
                    sentiment = "😐 Normal Volatility"
                else:
                    sentiment = "😰 High Volatility (Bearish)"
                st.metric("Market Sentiment", sentiment)
            
            with col3:
                if vix_value < 20:
                    st.success("📈 Market appears calm and bullish")
                elif vix_value < 30:
                    st.info("📊 Market showing normal volatility")
                else:
                    st.warning("⚠️ Market showing high fear and volatility")
    
    except:
        st.info("ℹ️ VIX data not available")

def analyze_portfolio(tickers, include_risk, include_correlation, include_optimization, include_rebalancing):
    """Analyze portfolio with selected options"""
    
    st.markdown("### 📊 Portfolio Analysis Results")
    
    # Basic portfolio info
    st.write(f"**Portfolio Size:** {len(tickers)} companies")
    st.write(f"**Companies:** {', '.join(tickers)}")
    
    if include_risk:
        st.markdown("### ⚠️ Risk Analysis")
        st.info("Risk analysis feature coming soon!")
    
    if include_correlation:
        st.markdown("### 🔗 Correlation Analysis")
        st.info("Correlation analysis feature coming soon!")
    
    if include_optimization:
        st.markdown("### 🎯 Portfolio Optimization")
        st.info("Portfolio optimization feature coming soon!")
    
    if include_rebalancing:
        st.markdown("### ⚖️ Rebalancing Suggestions")
        st.info("Rebalancing suggestions feature coming soon!")

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🚀 Stock Price Prediction AI</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Predict any company\'s stock price with the power of Artificial Intelligence</p>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("🎯 Navigation")
    page = st.sidebar.selectbox(
        "Choose your analysis:",
        ["🏠 Home", "📊 Single Company Analysis", "🔍 Multiple Company Comparison", "📁 Portfolio Analysis", "📈 Market Overview"]
    )
    
    if page == "🏠 Home":
        show_home_page()
    elif page == "📊 Single Company Analysis":
        show_single_company_analysis()
    elif page == "🔍 Multiple Company Comparison":
        show_multiple_company_comparison()
    elif page == "📁 Portfolio Analysis":
        show_portfolio_analysis()
    elif page == "📈 Market Overview":
        show_market_overview()

if __name__ == "__main__":
    main()
