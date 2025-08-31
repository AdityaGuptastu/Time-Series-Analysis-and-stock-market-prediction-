import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.preprocessing import MinMaxScaler
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("TensorFlow not available. LSTM model will be skipped.")
    TENSORFLOW_AVAILABLE = False

class StockPredictor:
    def __init__(self, ticker='AAPL', start_date='2018-01-01', end_date=None):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date if end_date else pd.Timestamp.now().strftime('%Y-%m-%d')
        self.data = None
        
    def load_data(self):
        """Load stock data from Yahoo Finance"""
        self.data = yf.download(self.ticker, start=self.start_date, end=self.end_date)
        return self.data
    
    def plot_time_series(self):
        """Plot the closing price time series"""
        plt.figure(figsize=(15, 6))
        sns.lineplot(data=self.data['Close'])
        plt.title(f'{self.ticker} Stock Price Over Time')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.grid(True)
        plt.show()
    
    def arima_prediction(self, train_size=0.8):
        """ARIMA model prediction"""
        train_size = int(len(self.data) * train_size)
        train_data = self.data['Close'][:train_size]
        test_data = self.data['Close'][train_size:]
        
        model = ARIMA(train_data, order=(5, 1, 0))
        results = model.fit()
        
        # Make predictions
        predictions = results.forecast(steps=len(test_data))
        
        return predictions, test_data
    
    def sarima_prediction(self, train_size=0.8):
        """SARIMA model prediction"""
        train_size = int(len(self.data) * train_size)
        train_data = self.data['Close'][:train_size]
        test_data = self.data['Close'][train_size:]
        
        model = SARIMAX(train_data, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
        results = model.fit()
        
        # Make predictions
        predictions = results.forecast(steps=len(test_data))
        
        return predictions, test_data
    
    def prophet_prediction(self, train_size=0.8):
        """Prophet model prediction"""
        train_size = int(len(self.data) * train_size)
        
        # Prepare data for Prophet
        df = self.data.reset_index()
        df = df[['Date', 'Close']]
        df.columns = ['ds', 'y']
        
        train_df = df[:train_size]
        test_df = df[train_size:]
        
        model = Prophet()
        model.fit(train_df)
        
        # Make predictions
        future = model.make_future_dataframe(periods=len(test_df))
        forecast = model.predict(future)
        
        return forecast['yhat'][-len(test_df):], test_df['y']
    
    def lstm_prediction(self, train_size=0.8, epochs=50, batch_size=32):
        """LSTM model prediction"""
        if not TENSORFLOW_AVAILABLE:
            print("TensorFlow not available. Skipping LSTM prediction.")
            return None, None
            
        train_size = int(len(self.data) * train_size)
        
        # Scale the data
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(self.data['Close'].values.reshape(-1, 1))
        
        # Create sequences
        def create_sequences(data, seq_length=60):
            X, y = [], []
            for i in range(len(data) - seq_length):
                X.append(data[i:(i + seq_length)])
                y.append(data[i + seq_length])
            return np.array(X), np.array(y)
        
        X, y = create_sequences(scaled_data)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # Build LSTM model
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
            LSTM(50),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        
        # Train model
        early_stopping = EarlyStopping(monitor='val_loss', patience=10)
        model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=[early_stopping]
        )
        
        # Make predictions
        predictions = model.predict(X_test)
        predictions = scaler.inverse_transform(predictions)
        
        return predictions, scaler.inverse_transform(y_test.reshape(-1, 1))
    
    def plot_predictions(self, predictions, test_data, model_name):
        """Plot predictions vs actual values"""
        fig = go.Figure()
        
        # Add traces
        fig.add_trace(go.Scatter(x=self.data.index[-len(test_data):],
                               y=test_data,
                               name='Actual'))
        fig.add_trace(go.Scatter(x=self.data.index[-len(predictions):],
                               y=predictions,
                               name=f'{model_name} Predictions'))
        
        # Update layout
        fig.update_layout(
            title=f'{model_name} Model Predictions vs Actual Values',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            template='plotly_white'
        )
        
        fig.show()

# Example usage
if __name__ == "__main__":
    # Initialize predictor
    predictor = StockPredictor(ticker='AAPL')
    
    # Load and visualize data
    data = predictor.load_data()
    predictor.plot_time_series()
    
    # Make predictions using different models
    print("Running ARIMA model...")
    arima_preds, arima_test = predictor.arima_prediction()
    
    print("Running SARIMA model...")
    sarima_preds, sarima_test = predictor.sarima_prediction()
    
    print("Running Prophet model...")
    prophet_preds, prophet_test = predictor.prophet_prediction()
    
    print("Running LSTM model...")
    lstm_preds, lstm_test = predictor.lstm_prediction()
    
    # Plot predictions
    predictor.plot_predictions(arima_preds, arima_test, 'ARIMA')
    predictor.plot_predictions(sarima_preds, sarima_test, 'SARIMA')
    predictor.plot_predictions(prophet_preds, prophet_test, 'Prophet')
    
    if lstm_preds is not None and lstm_test is not None:
        predictor.plot_predictions(lstm_preds.flatten(), lstm_test.flatten(), 'LSTM')
    else:
        print("LSTM predictions skipped due to TensorFlow unavailability.")
