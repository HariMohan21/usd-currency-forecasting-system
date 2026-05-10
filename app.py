import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from datetime import datetime
import numpy as np

st.set_page_config(page_title="USD Currency Forecast", layout="wide")

st.title("💱 USD Currency Exchange Rate Forecasting System")
st.write("Live USD exchange-rate forecasting using Yahoo Finance data and time-series modeling.")

currency_options = {
    "INR - Indian Rupee": "INR=X",
    "PKR - Pakistani Rupee": "PKR=X",
    "CNY - Chinese Yuan": "CNY=X"
}

currency_name = st.selectbox("Choose Currency", list(currency_options.keys()))
ticker = currency_options[currency_name]
currency_code = currency_name.split(" - ")[0]

forecast_year = st.slider("Select Forecast End Year", 2027, 2031, 2031)
forecast_end = f"{forecast_year}-12-31"

start_date = "2004-01-01"
today = datetime.today().strftime("%Y-%m-%d")


@st.cache_data
def load_data(ticker_symbol):
    data = yf.download(ticker_symbol, start=start_date, end=today, progress=False)
    data = data[["Close"]]
    data.dropna(inplace=True)
    data.reset_index(inplace=True)
    data.columns = ["Date", "Rate"]
    return data


data = load_data(ticker)

latest_rate = float(data["Rate"].iloc[-1])
latest_date = data["Date"].iloc[-1]

st.subheader(f"Historical USD to {currency_code} Exchange Rate")

col1, col2, col3 = st.columns(3)
col1.metric("Latest Actual Rate", round(latest_rate, 4))
col2.metric("Latest Date", str(latest_date.date()))
col3.metric("Total Records", len(data))

forecast_days = (pd.to_datetime(forecast_end) - pd.to_datetime(latest_date)).days

# Use recent 3 years
recent_start_date = latest_date - pd.DateOffset(years=3)
recent_data = data[data["Date"] >= recent_start_date].copy()
series = recent_data["Rate"].astype(float)

# Exponential smoothing base forecast
model = ExponentialSmoothing(
    series,
    trend="add",
    seasonal=None
)

fit_model = model.fit(optimized=True)
base_forecast = fit_model.forecast(forecast_days)

# Add realistic fluctuations
np.random.seed(42)

noise = np.random.normal(
    loc=0,
    scale=series.std() * 0.10,
    size=forecast_days
)

forecast_values = base_forecast.values + noise

forecast_values = pd.Series(forecast_values).rolling(
    window=21,
    min_periods=1
).mean()

# Start forecast from latest actual rate
adjustment = latest_rate - forecast_values.iloc[0]
forecast_values = forecast_values + adjustment

future_dates = pd.date_range(
    start=latest_date + pd.Timedelta(days=1),
    periods=forecast_days
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Rate": forecast_values
})

predicted_end_rate = float(forecast_df["Predicted Rate"].iloc[-1])
percent_change = ((predicted_end_rate - latest_rate) / latest_rate) * 100

col4, col5, col6 = st.columns(3)
col4.metric("Predicted End Rate", round(predicted_end_rate, 4))
col5.metric("Forecast Change %", f"{percent_change:.2f}%")
col6.metric("Forecast End Year", forecast_year)

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=data["Date"],
    y=data["Rate"],
    mode="lines",
    name="Actual Historical Data"
))

fig.add_trace(go.Scatter(
    x=forecast_df["Date"],
    y=forecast_df["Predicted Rate"],
    mode="lines",
    name="Forecast with Fluctuations"
))

fig.update_layout(
    title=f"USD to {currency_code} Forecast Until {forecast_year}",
    xaxis_title="Date",
    yaxis_title="Exchange Rate",
    template="plotly_white",
    height=600
)

st.plotly_chart(fig, use_container_width=True)

st.subheader(f"Predicted Daily USD to {currency_code} Exchange Rates Until {forecast_year}")
st.dataframe(forecast_df)

csv = forecast_df.to_csv(index=False)

st.download_button(
    label="Download Forecast CSV",
    data=csv,
    file_name=f"usd_{currency_code.lower()}_forecast_{forecast_year}.csv",
    mime="text/csv"
)

st.info(
    "Disclaimer: Forecasts are estimates based on historical trends and simulated market fluctuations. "
    "They should not be treated as guaranteed future currency values."
)