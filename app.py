import streamlit as st
import yfinance as yf
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly
from sklearn.metrics import root_mean_squared_error
from datetime import date, timedelta

st.title("Silver Price Prediction App 🥈")
st.write("Extracting the last 5 years of Silver price data from Yahoo Finance, testing the model using 1 year of data, and predicting the future year.")

# Extract 5 years of historical data for Silver (SI=F)
ticker = "SI=F"
end_date = date.today()
start_date = end_date - timedelta(days=5*365) # 5 years

st.subheader("Downloading Data...")
data = yf.download(ticker, start=start_date, end=end_date)
st.write("Last 5 days of data:", data.tail())

# Prepare data for Prophet
# Prophet expects columns 'ds' (datestamp) and 'y' (value)
df = data['Close'].reset_index()
df.rename(columns={'Date': 'ds', ticker: 'y'}, inplace=True)
# Convert 'ds' to timezone un-aware
if df['ds'].dt.tz is not None:
    df['ds'] = df['ds'].dt.tz_localize(None)
else:
    df['ds'] = pd.to_datetime(df['ds'])

# Split into train (first 4 years) and test (last 1 year)
train_size = int(len(df) * 0.8)  # Roughly 4 years
train_data = df.iloc[:train_size]
test_data = df.iloc[train_size:]

# Train the Prophet model
m = Prophet(daily_seasonality=True, yearly_seasonality=True)
m.fit(train_data)

# Predict on test data
st.subheader("Model Validation")
future_test = m.make_future_dataframe(periods=len(test_data))
forecast_test = m.predict(future_test)

# Calculate RMSE
predictions = forecast_test.iloc[-len(test_data):]['yhat'].values
actuals = test_data['y'].values
rmse = root_mean_squared_error(actuals, predictions)

st.write(f"**Root Mean Squared Error (RMSE) on testing data (1 year):** {rmse:.2f}")

# Train a new model on full data to predict the next 1 year
st.subheader("Future Forecast (Next 1 Year)")
full_model = Prophet(daily_seasonality=True, yearly_seasonality=True)
full_model.fit(df)

future = full_model.make_future_dataframe(periods=365)
forecast = full_model.predict(future)

# Plot the forecast
st.write("Forecast data for the next 1 year:")
fig = plot_plotly(full_model, forecast)
st.plotly_chart(fig)

st.write("To access this app, please keep the Streamlit server running locally or deploy this script to Streamlit Community Cloud.")
