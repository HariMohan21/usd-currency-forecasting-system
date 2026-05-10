import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from datetime import datetime

st.set_page_config(page_title="USD Currency Forecast", layout="wide")

st.title("USD Exchange Rate Prediction System")
st.write("Uses live Yahoo Finance data and Exponential Smoothing for currency forecasting.")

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
def load_data(ticker):
    data = yf.download(ticker, start=start_date, end=today)
    data = data[["Close"]]
    data.dropna(inplace=True)
    data.reset_index(inplace=True)
    data.columns = ["Date", "Rate"]
    return data

data = load_data(ticker)

latest_rate = data["Rate"].iloc[-1]
latest_date = data["Date"].iloc[-1]

st.subheader(f"Historical USD to {currency_code} Exchange Rate")

col1, col2, col3 = st.columns(3)
col1.metric("Latest Actual Rate", round(latest_rate, 4))
col2.metric("Latest Date", str(latest_date.date()))
col3.metric("Total Records", len(data))

forecast_days = (pd.to_datetime(forecast_end) - pd.to_datetime(latest_date)).days

recent_start_date = latest_date - pd.DateOffset(years=3)
recent_data = data[data["Date"] >= recent_start_date].copy()

series = recent_data["Rate"]

model = ExponentialSmoothing(
    series,
    trend="add",
    seasonal=None
)

fit_model = model.fit()
forecast_values = fit_model.forecast(forecast_days)

future_dates = pd.date_range(
    start=latest_date + pd.Timedelta(days=1),
    periods=forecast_days
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Rate": forecast_values.values
})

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
    name="Exponential Smoothing Forecast"
))

fig.update_layout(
    title=f"USD to {currency_code} Forecast Until {forecast_year}",
    xaxis_title="Date",
    yaxis_title="Exchange Rate",
    template="plotly_white"
)

st.plotly_chart(fig, width="stretch")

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
    "Disclaimer: This forecast uses Exponential Smoothing based on recent historical trends. "
    "It is an estimate and not a guaranteed future currency value."
)