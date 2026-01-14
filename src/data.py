import pandas as pd

def load_and_prepare_data():
    # Load dataset
    df = pd.read_csv("data/ircon.csv")

    # Convert Datetime column
    df['Datetime'] = pd.to_datetime(df['Datetime'])

    # Sort by time
    df = df.sort_values('Datetime')

    # Keep relevant columns
    df = df[['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']]

    # Remove missing values
    df = df.dropna()

    # -------- Feature Engineering --------

    # Daily return
    df['Return'] = df['Close'].pct_change()

    # Moving averages
    df['SMA_5'] = df['Close'].rolling(5).mean()
    df['SMA_10'] = df['Close'].rolling(10).mean()

    # Volatility
    df['Volatility'] = df['Return'].rolling(5).std()

    # -------- Target Variable --------
    # 1 = Price goes UP tomorrow
    # 0 = Price goes DOWN or stays same
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

    # Drop rows with NaN values
    df = df.dropna()

    return df


if __name__ == "__main__":
    df = load_and_prepare_data()
    print("✅ Data preparation completed")
    print(df[['Datetime', 'Close', 'Target']].head())