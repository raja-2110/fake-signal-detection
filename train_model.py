import pandas as pd
import numpy as np
import sqlite3
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
from datetime import datetime, timedelta
import logging

# Import the new data fetcher
from data_fetcher import StockDataFetcher

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Indian stock symbols for real data
INDIAN_STOCKS = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS',
                 'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS']

def generate_real_stock_data(num_samples_per_stock=100, training_period='2y'):
    """
    Generate real stock data with technical indicators for Indian stocks
    
    Args:
        num_samples_per_stock: Number of samples to generate per stock
        training_period: Period for historical data ('6mo', '1y', '2y', '5y')
    
    Returns:
        DataFrame with real stock data and technical indicators
    """
    print("Fetching real stock data from Yahoo Finance...")
    
    data_fetcher = StockDataFetcher()
    all_data = []
    
    for i, stock in enumerate(INDIAN_STOCKS):
        try:
            logger.info(f"Processing {stock} ({i+1}/{len(INDIAN_STOCKS)})")
            
            # Fetch historical data
            historical_data = data_fetcher.fetch_historical_data(stock, period=training_period)
            
            if historical_data is None or historical_data.empty:
                logger.warning(f"No historical data available for {stock}")
                continue
            
            # Calculate technical indicators for the entire dataset
            indicators_df = data_fetcher.calculate_technical_indicators(historical_data)
            
            if indicators_df.empty:
                logger.warning(f"Could not calculate indicators for {stock}")
                continue
            
            # Generate training samples based on historical data
            for j in range(min(num_samples_per_stock, len(historical_data))):
                # Use different time points from the historical data
                sample_data = historical_data.iloc[j].to_dict()
                
                # Calculate technical indicators for this specific point
                sample_indicators = data_fetcher.calculate_technical_indicators(historical_data.iloc[:j+1])
                
                if not sample_indicators.empty:
                    sample_latest = sample_indicators.iloc[0].to_dict()
                    
                    # Create label based on technical analysis logic
                    rsi = sample_latest['rsi']
                    macd = sample_latest['macd']
                    volatility = sample_latest['volatility']
                    
                    # Enhanced signal classification logic based on technical analysis
                    if (rsi < 30 and macd > 0) or (rsi > 70 and macd < 0):
                        label = 'Real Signal'
                    elif (rsi < 30 and macd < -2) or (rsi > 70 and macd > 2):
                        label = 'Fake Signal'
                    elif volatility > 0.05 and abs(macd) > 3:
                        label = 'Fake Signal'
                    elif (rsi > 80 or rsi < 20) and abs(macd) > 5:
                        label = 'Fake Signal'  # Extreme conditions with strong divergence
                    elif (30 <= rsi <= 70) and abs(macd) < 1:
                        label = 'Real Signal'  # Normal conditions with stable momentum
                    else:
                        # Use probability-based assignment for ambiguous cases
                        if np.random.random() > 0.5:
                            label = 'Real Signal'
                        else:
                            label = 'Fake Signal'
                    
                    all_data.append({
                        'stock': stock,
                        'rsi': round(rsi, 2),
                        'macd': round(macd, 3),
                        'sma': round(sample_latest['sma'], 2),
                        'ema': round(sample_latest['ema'], 2),
                        'volume': int(sample_latest['volume']),
                        'volatility': round(volatility, 4),
                        'label': label,
                        'timestamp': sample_data.get('Date', datetime.now()),
                        'current_price': sample_latest.get('current_price', sample_data.get('Close', 0)),
                        'company_name': sample_latest.get('company_name', stock.replace('.NS', ''))
                    })
            
            # Add delay to respect rate limits
            if i < len(INDIAN_STOCKS) - 1:
                import time
                time.sleep(1)  # 1 second delay between stocks
                
        except Exception as e:
            logger.error(f"Error processing {stock}: {str(e)}")
            continue
    
    logger.info(f"Generated {len(all_data)} real stock samples from {len(INDIAN_STOCKS)} stocks")
    return pd.DataFrame(all_data)

def create_database_and_tables():
    """
    Create SQLite database and required tables with updated schema for real-time data
    """
    print("Creating database and tables...")
    
    conn = sqlite3.connect('stock_signals.db')
    cursor = conn.cursor()
    
    # Create stock_data table with enhanced schema for real-time data
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS stock_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock TEXT NOT NULL,
            rsi REAL NOT NULL,
            macd REAL NOT NULL,
            sma REAL NOT NULL,
            ema REAL NOT NULL,
            volume INTEGER NOT NULL,
            volatility REAL NOT NULL,
            label TEXT NOT NULL,
            timestamp DATETIME NOT NULL,
            current_price REAL,
            change REAL,
            change_percent REAL,
            company_name TEXT,
            market_cap REAL,
            sector TEXT,
            industry TEXT
        )
    ''')
    
    # Create predictions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()

def save_data_to_database(df):
    """
    Save generated data to SQLite database with enhanced schema
    """
    print("Saving data to database...")
    
    conn = sqlite3.connect('stock_signals.db')
    cursor = conn.cursor()
    
    # Clear existing data
    cursor.execute("DELETE FROM stock_data")
    
    # Debug: Check DataFrame structure
    print(f"DataFrame shape: {df.shape}")
    print(f"DataFrame columns: {df.columns.tolist()}")
    print(f"Sample data:\n{df.head()}")
    
    # Check for null values
    null_counts = df.isnull().sum()
    print(f"Null counts:\n{null_counts}")
    
    # Clean the data - fill NaN values with appropriate defaults
    df_clean = df.copy()
    df_clean['rsi'] = df_clean['rsi'].fillna(50.0)  # Neutral RSI
    df_clean['sma'] = df_clean['sma'].fillna(df_clean['ema'])  # Use EMA as fallback
    df_clean['volatility'] = df_clean['volatility'].fillna(0.02)  # Default volatility
    
    # Add missing columns with default values
    df_clean['change'] = df_clean.get('change', 0.0)
    df_clean['change_percent'] = df_clean.get('change_percent', 0.0)
    df_clean['market_cap'] = df_clean.get('market_cap', 0.0)
    df_clean['sector'] = df_clean.get('sector', 'Unknown')
    df_clean['industry'] = df_clean.get('industry', 'Unknown')
    
    print(f"Cleaned DataFrame shape: {df_clean.shape}")
    print(f"Cleaned null counts:\n{df_clean.isnull().sum()}")
    
    # Insert data row by row to handle all fields
    for i, (_, row) in enumerate(df_clean.iterrows()):
        # Debug: Check specific row
        if i < 5:  # Only print first 5 rows for debugging
            print(f"Row {i}: RSI={row.get('rsi')}, MACD={row.get('macd')}, Label={row.get('label')}")
        
        # Ensure all required fields have valid values
        stock_data = (
            row.get('stock', 'UNKNOWN'),
            float(row.get('rsi', 50.0)),
            float(row.get('macd', 0.0)),
            float(row.get('sma', 0.0)),
            float(row.get('ema', 0.0)),
            int(row.get('volume', 0)),
            float(row.get('volatility', 0.02)),
            row.get('label', 'Unknown'),
            row.get('timestamp', datetime.now()).strftime('%Y-%m-%d %H:%M:%S'),
            float(row.get('current_price', 0.0)),
            float(row.get('change', 0.0)),
            float(row.get('change_percent', 0.0)),
            row.get('company_name', ''),
            float(row.get('market_cap', 0.0)),
            row.get('sector', ''),
            row.get('industry', '')
        )
        
        cursor.execute('''
            INSERT INTO stock_data
            (stock, rsi, macd, sma, ema, volume, volatility, label, timestamp,
             current_price, change, change_percent, company_name, market_cap, sector, industry)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', stock_data)
    
    conn.commit()
    conn.close()
    print(f"Saved {len(df)} records to database")

def train_model(df):
    """
    Train Random Forest model for fake signal detection
    """
    print("Training machine learning model...")
    
    # Prepare features and target
    feature_columns = ['rsi', 'macd', 'sma', 'ema', 'volume', 'volatility']
    X = df[feature_columns]
    y = df['label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest model
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # Print model performance
    print("\nModel Performance:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save model and scaler
    joblib.dump(model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    
    print("Model and scaler saved successfully!")
    
    return model, scaler

def main():
    """
    Main function to orchestrate the entire process
    """
    print("=== Fake Signal Detection Model Training ===")
    print("Generating real stock data from Yahoo Finance...")
    
    # Generate real data
    df = generate_real_stock_data(num_samples_per_stock=100, training_period='2y')
    
    if df.empty:
        print("Error: No data generated. Please check your internet connection and try again.")
        return
    
    # Create database with updated schema
    create_database_and_tables()
    
    # Save data to database
    save_data_to_database(df)
    
    # Train model
    model, scaler = train_model(df)
    
    print("\n=== Training Complete ===")
    print("Files created:")
    print("- stock_signals.db (SQLite database)")
    print("- model.pkl (trained Random Forest model)")
    print("- scaler.pkl (feature scaler)")
    print("\nData summary:")
    print(f"Total samples: {len(df)}")
    print(f"Real Signals: {len(df[df['label'] == 'Real Signal'])}")
    print(f"Fake Signals: {len(df[df['label'] == 'Fake Signal'])}")
    print(f"Stocks covered: {', '.join(df['stock'].unique())}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

if __name__ == "__main__":
    main()