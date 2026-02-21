import streamlit as st
import time
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import json



# Function to fetch stock data in batches
def get_stock_data_batch(stocks, start_date, end_date, delay=1):
    """Fetch historical stock data in batches with delay."""
    
    stock_data = []

    for stock in stocks:
        try:
            ticker = yf.Ticker(f"{stock}.NS")
            df = ticker.history(period="5y")   # <-- Stable method

            if not df.empty:
                df = df[['Close', 'Volume']].rename(
                    columns={'Close': stock, 'Volume': f"{stock}_Volume"}
                )
                stock_data.append(df)
                print(f"✅ Data fetched for {stock}")
            else:
                print(f"⚠️ No data available for {stock}")

        except Exception as e:
            print(f"❌ Error fetching data for {stock}: {e}")

        time.sleep(delay)

    if not stock_data:
        st.error("No valid stock data was fetched. Please check stock symbols.")
        st.stop()

    final_data = pd.concat(stock_data, axis=1)
    return final_data


# Function to calculate RSI
def calculate_rsi(data, window=14):
    """Calculate the Relative Strength Index (RSI)."""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# Cost function for classical optimization
def create_cost_function_with_indicators(daily_returns, mean_returns, sma_weights, rsi_weights, volume_weights,
                                         target_return, return_weight=50.0, sma_weight=1.0, rsi_weight=1.0,
                                         volume_weight=1.0):
    """Define the cost function for portfolio optimization with indicators."""
    covariance_matrix = np.cov(daily_returns.T)

    def cost_function(weights):
        weights = np.array(weights, dtype=np.float64)
        weights = weights / np.sum(weights)  # Normalize weights

        # Portfolio return and risk
        portfolio_return = np.dot(mean_returns, weights)
        portfolio_risk = np.sqrt(np.dot(weights.T, np.dot(covariance_matrix, weights)))

        # SMA, RSI, and volume penalties
        sma_penalty = np.sum(np.abs(sma_weights - weights)) * sma_weight
        rsi_penalty = np.sum(np.abs(rsi_weights - weights)) * rsi_weight
        volume_penalty = np.sum(np.abs(volume_weights - weights)) * volume_weight

        # Weighted cost function
        return_penalty = (target_return - portfolio_return) ** 2 * return_weight
        total_cost = portfolio_risk + return_penalty + sma_penalty + rsi_penalty + volume_penalty

        return total_cost

    return cost_function


# Classical portfolio optimization
def optimize_portfolio_classical(daily_returns, mean_returns, sma_weights, rsi_weights, volume_weights, target_return,
                                 num_stocks):
    """Optimize portfolio weights using classical optimization."""
    cost_function = create_cost_function_with_indicators(daily_returns, mean_returns, sma_weights, rsi_weights,
                                                         volume_weights, target_return)

    # Initial weights and bounds
    initial_weights = np.ones(num_stocks) / num_stocks
    bounds = [(0, 1) for _ in range(num_stocks)]
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})  # Sum of weights must equal 1

    # Optimize
    result = minimize(cost_function, initial_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x


def enhanced_visualizations(stock_data, selected_stocks, optimized_weights, mean_returns, actual_returns):
    """Generate professional visualizations for investor presentation."""
    st.write("### Risk vs Return of Selected Stocks")
    stock_risks = stock_data[selected_stocks].pct_change().std() * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(stock_risks, mean_returns * 252, c='blue', alpha=0.7, edgecolors='k', s=100)
    for i, stock in enumerate(selected_stocks):
        ax.text(stock_risks[i], mean_returns[i] * 252, stock, fontsize=9)
    ax.set_xlabel('Risk (Annualized Standard Deviation)')
    ax.set_ylabel('Return (Annualized Mean)')
    ax.set_title('Risk vs Return for Selected Stocks')
    ax.grid(True)
    st.pyplot(fig)

    st.write("### Cumulative Returns Over Time")
    cumulative_returns = (1 + stock_data[selected_stocks].pct_change()).cumprod()
    fig, ax = plt.subplots(figsize=(10, 6))
    cumulative_returns.plot(ax=ax, linewidth=2)
    ax.set_title('Cumulative Returns of Selected Stocks')
    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative Return')
    ax.legend(loc='upper left')
    st.pyplot(fig)

    st.write("### Expected Returns vs Actual Returns")
    fig, ax = plt.subplots(figsize=(12, 7))
    width = 0.35
    x = np.arange(len(selected_stocks))
    ax.bar(x - width / 2, mean_returns * 252 * 100, width, label='Expected Returns (%)', color='royalblue',
           edgecolor='k')
    ax.bar(x + width / 2, actual_returns * 100, width, label='Actual Returns (%)', color='limegreen', edgecolor='k')
    for i in range(len(selected_stocks)):
        ax.text(x[i] - width / 2, (mean_returns[i] * 252 * 100) + 1, f"{mean_returns[i] * 252 * 100:.2f}%", ha='center')
        ax.text(x[i] + width / 2, (actual_returns[i] * 100) + 1, f"{actual_returns[i] * 100:.2f}%", ha='center')
    ax.set_ylabel('Return (%)')
    ax.set_xlabel('Stocks')
    ax.set_title('Expected vs Actual Returns for Selected Stocks')
    ax.set_xticks(x)
    ax.set_xticklabels(selected_stocks, rotation=45, fontsize=10)
    ax.legend(loc='upper left')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    st.pyplot(fig)


# Streamlit App
def main():
    st.title("Portfolio Optimization with Forecasting")

    available_stock_symbols = [
        'RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ICICIBANK', 'SBIN', 'ADANIGREEN',
        'BAJAJFINSV', 'MARUTI', 'HINDUNILVR', 'ITC', 'ASIANPAINT', 'WIPRO', 'M&M',
        'ONGC', 'TATAMOTORS', 'BAJAJFINANCE', 'LUPIN', 'HCLTECH', 'BHARTIARTL'
    ]

    selected_stocks = st.multiselect("Select stocks for your portfolio", available_stock_symbols)

    if selected_stocks:
        total_investment = st.number_input("Enter your total investment amount (in INR):", min_value=1.0)
        start_date = st.date_input("Select start date", value=pd.to_datetime("2022-11-01"))
        end_date = st.date_input(
            "Select end date",
            value=pd.Timestamp.today()
        )

        user_email = st.text_input("Enter your email to save portfolio")

        if st.button("Optimize Portfolio"):
            st.write("Fetching stock data...")
            stock_data = get_stock_data_batch(selected_stocks, start_date, end_date, delay=1)
            stock_data = stock_data.ffill().bfill()

            daily_returns = stock_data[selected_stocks].pct_change().dropna()
            mean_returns = daily_returns.mean(axis=0)
            sma_weights = stock_data[selected_stocks].rolling(window=20).mean().iloc[-1]
            volume_weights = stock_data[[f"{stock}_Volume" for stock in selected_stocks]].iloc[-1]
            volume_weights = volume_weights / volume_weights.sum()

            rsi_values = stock_data[selected_stocks].apply(calculate_rsi, window=14).iloc[-1]
            rsi_weights = rsi_values / 100

            st.write("Optimizing portfolio using classical optimization...")
            target_return = 0.15 / 252
            optimized_weights = optimize_portfolio_classical(
                daily_returns.values, mean_returns.values, sma_weights.values, rsi_weights.values,
                volume_weights.values, target_return, len(selected_stocks)
            )

            st.write("### Optimized Portfolio Weights")
            portfolio_summary = pd.DataFrame({
                'Stock': selected_stocks,
                'Weight (%)': optimized_weights * 100
            })
            st.dataframe(portfolio_summary)

            # Calculate optimized quantities and total return
            optimized_quantities = (optimized_weights * total_investment) / stock_data[selected_stocks].iloc[-1]
            total_return = np.dot(mean_returns.values, optimized_weights) * 252  # Annualized return

            st.write("### Optimized Quantities to Purchase")
            for stock, quantity in zip(selected_stocks, optimized_quantities):
                st.write(f"{stock}: {quantity:.2f} shares")

            st.write(f"### Total Expected Annual Return: {total_return:.2%}")

            st.write("### Portfolio Allocation Pie Chart")
            fig, ax = plt.subplots()
            ax.pie(optimized_weights, labels=selected_stocks, autopct='%1.1f%%', startangle=90)
            ax.axis('equal')
            st.pyplot(fig)

            # Expected vs Actual Returns Comparison
            actual_returns = (stock_data[selected_stocks].iloc[-1] - stock_data[selected_stocks].iloc[0]) / stock_data[
                selected_stocks].iloc[0] * 100
            expected_returns = mean_returns.values * 252  # Annualized

            # Ensure email is entered before saving
            if user_email and user_email.strip():
                try:
                    if not selected_stocks:
                        st.warning("Please select at least one stock before saving.")
                    else:
                        allocation_dict = {stock: float(qty) for stock, qty in
                                           zip(selected_stocks, optimized_quantities)}
                        if np.isnan(total_return):
                            total_return = 0.0  # Avoid NaN issue

                        db.collection("portfolios").document(user_email.strip()).set({
                            "stocks": selected_stocks,
                            "investment_amount": float(total_investment),
                            "allocations": allocation_dict,
                            "expected_annual_return": float(total_return)
                        })
                        st.success("Portfolio saved successfully!")
                except Exception as e:
                    st.error(f"Error saving to Firebase: {e}")
            else:
                st.warning("Please enter a valid email to save the portfolio.")
            # Calculate Expected vs Actual Returns
            

if __name__ == "__main__":
    main()
# conda activate stock_prediction_env
# conda activate finqube_env