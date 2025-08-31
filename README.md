# Stock Market Analysis and Prediction

A Python-based application for stock market analysis and price prediction using various time series techniques.

## Features

- **Stock Data Download**: Fetch historical stock data from Yahoo Finance
- **Price Prediction**: Multiple prediction methods including:
  - Simple Moving Average (SMA)
  - Linear Trend Analysis
- **Data Visualization**: Interactive plots of stock prices and predictions
- **Streamlit Web Interface**: User-friendly web interface (in development)

## Prerequisites

- Python 3.7+
- Required Python packages (install via `pip install -r requirements.txt`):
  - pandas
  - numpy
  - yfinance
  - matplotlib
  - streamlit (for the web interface)


## Usage

### Command Line Usage

Run the prediction script with default settings:
```bash
python simple_stock_prediction.py
```

### Web Interface

To use the Streamlit web interface (in development):
```bash
streamlit run Trading_app.py
```

## Configuration

You can modify the following parameters in `simple_stock_prediction.py`:
- `STOCK`: Stock symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')
- `START_DATE`: Start date for historical data (2022-01-01)
- `END_DATE`: End date for historical data (2024-01-01)
- `PREDICTION_DAYS`: Number of days to predict into the future 30 days

## Project Structure

- `simple_stock_prediction.py`: Main script for stock price prediction
- `Trading_app.py`: Streamlit web interface (in development)
- `stock_prediction.py`: Additional prediction methods (if any)

