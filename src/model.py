import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ===============================
# 1. LOAD DATA
# ===============================
df = pd.read_csv("data/ircon.csv")

df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.sort_values('Datetime')

df = df[['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']]
df = df.dropna()

# ===============================
# 2. FEATURE ENGINEERING
# ===============================
df['Return'] = df['Close'].pct_change()
df['SMA_5'] = df['Close'].rolling(5).mean()
df['SMA_10'] = df['Close'].rolling(10).mean()
df['Volatility'] = df['Return'].rolling(5).std()

# ===============================
# 3. TARGET VARIABLE
# ===============================
df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
df = df.dropna()

# ===============================
# 4. TRAIN / TEST SPLIT (TIME-BASED)
# ===============================
features = ['SMA_5', 'SMA_10', 'Volatility']
X = df[features]
y = df['Target']

split = int(0.7 * len(df))
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# ===============================
# 5. SCALE FEATURES
# ===============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===============================
# 6. MODEL TRAINING
# ===============================
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

preds = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, preds)

print("\n===============================")
print(f"MODEL ACCURACY: {accuracy:.2f} ({accuracy*100:.2f}%)")
print("===============================\n")

# ===============================
# 7. SIGNAL GENERATION (IMPROVED)
# ===============================
probs = model.predict_proba(X_test_scaled)

df_test = df.iloc[split:].copy()
df_test['Prob_UP'] = probs[:, 1]

# Stronger confidence filter
df_test['Signal'] = 0
df_test.loc[df_test['Prob_UP'] >= 0.65, 'Signal'] = 1
df_test.loc[df_test['Prob_UP'] <= 0.35, 'Signal'] = -1

# Trend filter
df_test.loc[df_test['SMA_5'] <= df_test['SMA_10'], 'Signal'] = \
    df_test.loc[df_test['SMA_5'] <= df_test['SMA_10'], 'Signal'].replace(1, 0)

df_test.loc[df_test['SMA_5'] >= df_test['SMA_10'], 'Signal'] = \
    df_test.loc[df_test['SMA_5'] >= df_test['SMA_10'], 'Signal'].replace(-1, 0)

# Volatility regime filter
vol_threshold = df['Volatility'].median()
df_test = df_test[df_test['Volatility'] < vol_threshold]

print("\nFILTERED SIGNAL SAMPLE:")
print(df_test[['Datetime', 'Close', 'Signal']].head())

# ===============================
# 8. BACKTESTING (IMPROVED)
# ===============================
df_test['Position'] = df_test['Signal'].shift(1).fillna(0)
df_test['Market_Return'] = df_test['Close'].pct_change()
df_test['Strategy_Return'] = df_test['Position'] * df_test['Market_Return']
df_test = df_test.dropna()

df_test['Equity_Curve'] = (1 + df_test['Strategy_Return']).cumprod()
final_return = df_test['Equity_Curve'].iloc[-1] - 1

# ===============================
# 9. SHARPE RATIO
# ===============================
mean_return = df_test['Strategy_Return'].mean()
std_return = df_test['Strategy_Return'].std()
sharpe_ratio = (mean_return / std_return) * np.sqrt(252)

# ===============================
# 10. MAX DRAWDOWN
# ===============================
rolling_max = df_test['Equity_Curve'].cummax()
drawdown = df_test['Equity_Curve'] / rolling_max - 1
max_drawdown = drawdown.min()

# ===============================
# 11. FINAL RESULTS
# ===============================
print("\n================ FINAL RESULTS ================")
print(f"Accuracy           : {accuracy*100:.2f}%")
print(f"Cumulative Return  : {final_return*100:.2f}%")
print(f"Sharpe Ratio       : {sharpe_ratio:.2f}")
print(f"Max Drawdown       : {max_drawdown*100:.2f}%")
print("================================================")