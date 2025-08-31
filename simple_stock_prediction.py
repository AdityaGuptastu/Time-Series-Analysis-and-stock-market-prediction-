# Simple Stock Market Prediction
# This script predicts stock prices using different methods

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

# Step 1: Get Stock Data
def get_stock_data(stock_symbol, start_date, end_date):
    """Download stock data from Yahoo Finance"""
    print(f"Downloading {stock_symbol} stock data...")
    data = yf.download(stock_symbol, start=start_date, end=end_date)
    return data

# Step 2: Simple Moving Average Prediction
def moving_average_prediction(data, window=20):
    """Predict using moving average"""
    data['MA'] = data['Close'].rolling(window=window).mean()
    return data

# Step 3: Linear Trend Prediction
def linear_trend_prediction(data, days_ahead=30):
    """Predict using linear trend"""
    # Create a simple trend line
    x = np.arange(len(data))
    y = data['Close'].values
    
    # Fit a line (y = mx + b)
    slope, intercept = np.polyfit(x, y, 1)
    
    # Predict future prices
    future_x = np.arange(len(data), len(data) + days_ahead)
    future_prices = slope * future_x + intercept
    
    return future_prices

# Step 4: Plot Results
def plot_results(data, future_prices, stock_symbol):
    """Plot the stock data and predictions"""
    plt.figure(figsize=(12, 6))
    
    # Plot historical prices
    plt.plot(data.index, data['Close'], label='Actual Price', color='blue')
    
    # Plot moving average
    plt.plot(data.index, data['MA'], label='Moving Average', color='orange')
    
    # Plot future predictions
    future_dates = pd.date_range(start=data.index[-1], periods=len(future_prices)+1)[1:]
    plt.plot(future_dates, future_prices, label='Future Prediction', color='red', linestyle='--')
    
    plt.title(f'{stock_symbol} Stock Price Prediction')
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True)
    plt.show()

# Main Program
if __name__ == "__main__":
    # Settings - You can change these
    STOCK = "AAPL"  # Apple stock (you can change to GOOGL, MSFT, etc.)
    START_DATE = "2022-01-01"
    END_DATE = "2024-01-01"
    DAYS_TO_PREDICT = 30
    
    print("=== Simple Stock Prediction ===")
    print(f"Stock: {STOCK}")
    print(f"Period: {START_DATE} to {END_DATE}")
    print(f"Predicting next {DAYS_TO_PREDICT} days")
    print("-" * 40)
    
    # Step 1: Get the data
    stock_data = get_stock_data(STOCK, START_DATE, END_DATE)
    
    # Step 2: Calculate moving average
    stock_data = moving_average_prediction(stock_data)
    
    # Step 3: Predict future prices
    future_predictions = linear_trend_prediction(stock_data, DAYS_TO_PREDICT)
    
    # Step 4: Show results
    current_price = float(stock_data['Close'].iloc[-1])
    predicted_price = float(future_predictions[-1])
    
    print(f"\nCurrent Price: ${current_price:.2f}")
    print(f"Predicted Price in {DAYS_TO_PREDICT} days: ${predicted_price:.2f}")
    
    if predicted_price > current_price:
        print("📈 Prediction: Price will GO UP")
    else:
        print("📉 Prediction: Price will GO DOWN")
    
    # Step 5: Show the chart
    plot_results(stock_data, future_predictions, STOCK)
    
    print("\n✅ Done! Check the chart that opened.")
