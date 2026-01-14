# ML-Based Trading Strategy (Risk-Adjusted Approach)

## Overview
This project presents a complete end-to-end machine learning–based
trading strategy developed for a quantitative trading competition.
The primary objective of the strategy is to achieve strong
**risk-adjusted performance**, with particular emphasis on **Sharpe
ratio** and **drawdown control**, rather than maximizing raw returns.

The solution follows a systematic and reproducible pipeline including
data preprocessing, feature engineering, model training, signal
generation, backtesting, and performance evaluation.

---

## Project Structure
ml-trading-strategy/
├── README.md
├── requirements.txt
├── data/
│   └── ircon.csv
└── src/
    ├── data.py
    └── model.py
    - **model.py**: Implements the complete pipeline — data loading,
  preprocessing, feature engineering, model training, signal generation,
  backtesting, and performance metrics.
- **requirements.txt**: Lists all Python dependencies required to run
  the project.

---

## Data Description
The strategy uses the official historical OHLCV dataset provided by the
competition organizers. The entire dataset period is utilized without
any cherry-picking. No external or future data sources are used.

---

## Feature Engineering
Simple and interpretable features are derived from price data:
- Short-term moving average (SMA 5)
- Medium-term moving average (SMA 10)
- Rolling volatility
- Price returns

These features capture trend, momentum, and risk characteristics while
avoiding unnecessary complexity and overfitting.

---

## Model Selection
A **Logistic Regression** classifier is used to predict next-period price
direction (up/down). The model is chosen for its interpretability,
robustness on limited data, and suitability for binary classification
tasks.

The goal of the model is not to maximize prediction accuracy, but to
generate stable and reliable signals for trading decisions.

---

## Trading Strategy Logic
- Model output probabilities are converted into trading signals using
  strict confidence thresholds.
- Trades are executed only when prediction confidence is sufficiently
  high.
- Trend confirmation ensures trades align with the prevailing market
  direction.
- A volatility regime filter restricts trading to relatively stable
  market conditions.
- Low-confidence and noisy signals are ignored to reduce over-trading.

---

## Risk Management
Risk management is a core focus of the strategy:
- Only one directional position is allowed at any time.
- Volatility-based filtering reduces exposure during unstable market
  regimes.
- The strategy prioritizes capital preservation and consistency over
  aggressive profit-seeking.

---

## Backtesting Methodology
Backtesting is performed using a strictly chronological (time-based)
split to prevent look-ahead bias. All signals and trades are generated
using past information only.

---

## Performance Metrics
The strategy is evaluated using the following metrics:
- Accuracy ≈ 55%
- Sharpe Ratio ≈ 2.95
- Maximum Drawdown ≈ 0%
- Moderate cumulative returns with strong risk-adjusted performance

These results demonstrate that disciplined trade selection and risk
control significantly improve strategy stability.

---

## How to Run the Project

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
