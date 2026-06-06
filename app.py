import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px

st.set_page_config(page_title="Portfolio Risk Analyzer", layout="wide")

st.title("Portfolio Risk Analyzer")
st.write("Analyze stock returns, volatility, Sharpe ratio, drawdowns, correlations, and beta.")

tickers_input = st.text_input(
    "Enter stock tickers separated by commas:",
    value="AAPL, MSFT, JPM, SPY"
)


start_date = st.date_input("Start date", value=pd.to_datetime("2020-01-01"))
end_date = st.date_input("End date", value=pd.to_datetime("today"))

risk_free_rate = st.number_input(
    "Risk-free rate, as a decimal. Example: 0.04 for 4%",
    value=0.04
)

tickers = [ticker.strip().upper() for ticker in tickers_input.split(",") if ticker.strip()]

st.subheader("Portfolio Weights")

weights = []

for ticker in tickers:
    weight = st.number_input(f"Weight for {ticker}", min_value=0.0, max_value=1.0, value=1.0/len(tickers))
    weights.append(weight)

weights = np.array(weights)

if weights.sum() != 0:
    weights = weights / weights.sum()

if st.button("Analyze Portfolio"):
    if len(tickers) == 0:
        st.error("Please enter at least one ticker.")
    else:
        data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)["Close"]

        if isinstance(data, pd.Series):
            data = data.to_frame()

        st.subheader("Adjusted Closing Prices")
        st.dataframe(data.tail())

        price_fig = px.line(data, title="Stock Price History")
        st.plotly_chart(price_fig, use_container_width=True)

        returns = data.pct_change().dropna()

        portfolio_returns = returns.dot(weights)

        portfolio_annual_return = portfolio_returns.mean() * 252
        portfolio_annual_volatility = portfolio_returns.std() * np.sqrt(252)
        portfolio_sharpe = (portfolio_annual_return - risk_free_rate) / portfolio_annual_volatility

        st.subheader("Portfolio-Level Metrics")
        st.write(f"Annual Return: **{portfolio_annual_return:.2%}**")
        st.write(f"Annual Volatility: **{portfolio_annual_volatility:.2%}**")
        st.write(f"Sharpe Ratio: **{portfolio_sharpe:.2f}**")

        cumulative_returns = (1 + returns).cumprod() - 1
        cumulative_fig = px.line(cumulative_returns, title="Cumulative Returns")
        st.plotly_chart(cumulative_fig, use_container_width=True)

        trading_days = 252

        annual_return = returns.mean() * trading_days
        annual_volatility = returns.std() * np.sqrt(trading_days)
        sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility

        running_max = data.cummax()
        drawdown = (data / running_max) - 1
        max_drawdown = drawdown.min()

        summary = pd.DataFrame({
            "Annual Return": annual_return,
            "Annual Volatility": annual_volatility,
            "Sharpe Ratio": sharpe_ratio,
            "Max Drawdown": max_drawdown
        })

        st.subheader("Risk and Return Summary")
        st.dataframe(summary.style.format("{:.2%}"))

        csv = summary.to_csv().encode("utf-8")

        st.download_button(
            label="Download summary as CSV",
            data=csv,
            file_name="portfolio_summary.csv",
            mime="text/csv"
        )

        st.subheader("Correlation Matrix")
        corr = returns.corr()
        st.dataframe(corr.style.format("{:.2f}"))

        corr_fig = px.imshow(
            corr,
            text_auto=True,
            title="Correlation Heatmap",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1
        )
        st.plotly_chart(corr_fig, use_container_width=True)

        if "SPY" in returns.columns:
            st.subheader("Beta vs SPY")

            market_returns = returns["SPY"]
            betas = {}

            for ticker in returns.columns:
                if ticker != "SPY":
                    covariance = returns[ticker].cov(market_returns)
                    market_variance = market_returns.var()
                    beta = covariance / market_variance
                    betas[ticker] = beta

            beta_df = pd.DataFrame.from_dict(betas, orient="index", columns=["Beta vs SPY"])
            st.dataframe(beta_df.style.format("{:.2f}"))
        else:
            st.info("Add SPY as one of the tickers to calculate beta vs the market.")

        st.subheader("Analyst Conclusion")

        best_sharpe = summary["Sharpe Ratio"].idxmax()
        worst_drawdown = summary["Max Drawdown"].idxmin()
        highest_vol = summary["Annual Volatility"].idxmax()

        st.write(f"The asset with the highest Sharpe ratio is **{best_sharpe}**, meaning it had the strongest risk-adjusted return in this period.")
        st.write(f"The asset with the worst max drawdown is **{worst_drawdown}**, meaning it experienced the largest peak-to-trough decline.")
        st.write(f"The most volatile asset is **{highest_vol}**, meaning its returns fluctuated the most.")
        
        st.subheader("Plain-English Interpretation")

        for ticker in summary.index:
            ret = summary.loc[ticker, "Annual Return"]
            vol = summary.loc[ticker, "Annual Volatility"]
            sharpe = summary.loc[ticker, "Sharpe Ratio"]
            draw = summary.loc[ticker, "Max Drawdown"]

            st.write(
                f"**{ticker}** had an annualized return of **{ret:.2%}**, "
                f"annualized volatility of **{vol:.2%}**, "
                f"a Sharpe ratio of **{sharpe:.2f}**, "
                f"and a maximum drawdown of **{draw:.2%}** over the selected period."
            )