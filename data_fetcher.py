import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
from typing import Dict, List, Optional, Tuple
import sqlite3
from functools import lru_cache
import random
import requests
from requests.exceptions import RequestException

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Rate limiting configuration
API_RATE_LIMIT = 5  # requests per second
API_CALLS = []
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds

class StockDataFetcher:
    """
    Real-time stock data fetching and technical analysis for Indian stocks
    """
    
    def __init__(self, cache_timeout: int = 300):
        """
        Initialize the data fetcher
        
        Args:
            cache_timeout: Cache timeout in seconds (default: 5 minutes)
        """
        self.cache_timeout = cache_timeout
        self.cache = {}
        self.last_fetch_time = {}
        self.cache_hits = 0
        self.cache_misses = 0
        
        # Indian stock symbols for NSE
        self.indian_stocks = [
            'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS',
            'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS'
        ]
        
        # Cache different data types separately
        self.cache_types = ['historical', 'realtime', 'indicators', 'stock_info']
        
        logger.info("StockDataFetcher initialized with Indian stocks: %s", self.indian_stocks)
    
    def _is_cache_valid(self, symbol: str, cache_type: str = 'historical') -> bool:
        """Check if cache is still valid for the given symbol and cache type"""
        cache_key = f"{symbol}_{cache_type}"
        if cache_key not in self.last_fetch_time:
            return False
        
        return (datetime.now() - self.last_fetch_time[cache_key]).seconds < self.cache_timeout
    
    def _respect_rate_limit(self):
        """Respect API rate limits by implementing delay"""
        global API_CALLS
        
        # Remove old calls (older than 1 second)
        current_time = time.time()
        API_CALLS = [call_time for call_time in API_CALLS if current_time - call_time < 1.0]
        
        # If we've hit the rate limit, wait
        if len(API_CALLS) >= API_RATE_LIMIT:
            sleep_time = 1.0 - (current_time - API_CALLS[0])
            if sleep_time > 0:
                logger.debug("Rate limit reached, waiting %.2f seconds", sleep_time)
                time.sleep(sleep_time)
        
        # Record this API call
        API_CALLS.append(current_time)
    
    def _handle_api_error(self, symbol: str, error: Exception, operation: str) -> None:
        """Handle API errors with appropriate logging and retry logic"""
        error_type = type(error).__name__
        
        if error_type in ['HTTPError', 'ConnectionError', 'Timeout', 'TooManyRequests']:
            logger.warning(f"API error for {symbol} during {operation}: {error_type}")
        else:
            logger.error(f"Unexpected error for {symbol} during {operation}: {str(error)}")
        
        # Check if it's a rate limiting error
        if error_type in ['TooManyRequests', 'HTTPError'] and hasattr(error, 'response'):
            status_code = getattr(error.response, 'status_code', None)
            if status_code == 429:  # Too Many Requests
                retry_after = getattr(error.response, 'headers', {}).get('Retry-After', RETRY_DELAY)
                logger.info(f"Rate limited by API. Retrying after {retry_after} seconds")
                time.sleep(float(retry_after))
    
    def _update_cache(self, symbol: str, data: pd.DataFrame, cache_type: str = 'historical'):
        """Update cache with new data"""
        cache_key = f"{symbol}_{cache_type}"
        self.cache[cache_key] = data
        self.last_fetch_time[cache_key] = datetime.now()
        logger.debug("Cache updated for %s (%s)", symbol, cache_type)
    
    def _get_cache_key(self, symbol: str, cache_type: str) -> str:
        """Generate cache key for symbol and cache type"""
        return f"{symbol}_{cache_type}"
    
    def _get_from_cache(self, symbol: str, cache_type: str) -> Optional[pd.DataFrame]:
        """Get data from cache if valid"""
        cache_key = self._get_cache_key(symbol, cache_type)
        
        if cache_key in self.cache and self._is_cache_valid(symbol, cache_type):
            self.cache_hits += 1
            logger.debug("Cache hit for %s (%s)", symbol, cache_type)
            return self.cache[cache_key]
        else:
            self.cache_misses += 1
            logger.debug("Cache miss for %s (%s)", symbol, cache_type)
            return None
    
    def fetch_historical_data(self, symbol: str, period: str = '1y', interval: str = '1d') -> Optional[pd.DataFrame]:
        """
        Fetch historical stock data from Yahoo Finance with error handling and rate limiting
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE.NS')
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval: Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
        
        Returns:
            DataFrame with historical stock data
        """
        for attempt in range(MAX_RETRIES):
            try:
                logger.info("Fetching historical data for %s (attempt %d/%d)", symbol, attempt + 1, MAX_RETRIES)
                
                # Check cache first
                cached_data = self._get_from_cache(symbol, 'historical')
                if cached_data is not None:
                    logger.debug("Returning cached data for %s", symbol)
                    return cached_data
                
                # Respect rate limits
                self._respect_rate_limit()
                
                # Fetch data from Yahoo Finance
                ticker = yf.Ticker(symbol)
                data = ticker.history(period=period, interval=interval)
                
                if data.empty:
                    logger.warning("No data returned for %s", symbol)
                    return None
                
                # Reset index to make Date a column
                data = data.reset_index()
                
                # Ensure proper column names
                data.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
                
                # Convert Date to datetime
                data['Date'] = pd.to_datetime(data['Date'])
                
                # Cache the data
                self._update_cache(symbol, data, 'historical')
                
                logger.info("Successfully fetched %d rows of data for %s", len(data), symbol)
                return data
                
            except Exception as e:
                self._handle_api_error(symbol, e, "fetch_historical_data")
                
                if attempt < MAX_RETRIES - 1:
                    # Add jitter to avoid thundering herd
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = RETRY_DELAY * (attempt + 1) * jitter
                    logger.info(f"Retrying in {wait_time:.2f} seconds...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to fetch historical data for {symbol} after {MAX_RETRIES} attempts")
                    return None
    
    def fetch_realtime_data(self, symbol: str) -> Optional[Dict]:
        """
        Fetch real-time stock data with error handling and rate limiting
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE.NS')
        
        Returns:
            Dictionary with current stock data
        """
        for attempt in range(MAX_RETRIES):
            try:
                logger.info("Fetching real-time data for %s (attempt %d/%d)", symbol, attempt + 1, MAX_RETRIES)
                
                # Respect rate limits
                self._respect_rate_limit()
                
                ticker = yf.Ticker(symbol)
                
                # Get current price info
                current_data = ticker.history(period='1d', interval='1m')
                
                if current_data.empty:
                    logger.warning("No current data available for %s", symbol)
                    return None
                
                # Get latest quote
                quote = ticker.info
                
                # Calculate current price (use the latest available)
                latest_data = current_data.iloc[-1]
                current_price = latest_data['Close']
                
                # Get previous close for change calculation
                prev_close = quote.get('previousClose', current_price)
                
                real_time_data = {
                    'symbol': symbol,
                    'current_price': current_price,
                    'previous_close': prev_close,
                    'change': current_price - prev_close,
                    'change_percent': ((current_price - prev_close) / prev_close) * 100,
                    'volume': int(latest_data['Volume']),
                    'timestamp': datetime.now(),
                    'company_name': quote.get('longName', symbol.replace('.NS', '')),
                    'market_cap': quote.get('marketCap'),
                    'pe_ratio': quote.get('trailingPE'),
                    'dividend_yield': quote.get('dividendYield')
                }
                
                logger.info("Real-time data fetched for %s: Price ₹%.2f", symbol, current_price)
                return real_time_data
                
            except Exception as e:
                self._handle_api_error(symbol, e, "fetch_realtime_data")
                
                if attempt < MAX_RETRIES - 1:
                    # Add jitter to avoid thundering herd
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = RETRY_DELAY * (attempt + 1) * jitter
                    logger.info(f"Retrying in {wait_time:.2f} seconds...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to fetch real-time data for {symbol} after {MAX_RETRIES} attempts")
                    return None
    
    def calculate_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators for stock data
        
        Args:
            data: DataFrame with stock data (must have 'Close', 'High', 'Low', 'Volume' columns)
        
        Returns:
            DataFrame with additional technical indicators
        """
        try:
            if data.empty:
                return data
            
            df = data.copy()
            
            # Calculate RSI (Relative Strength Index)
            def calculate_rsi(prices, period=14):
                delta = prices.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
                rs = gain / loss
                rsi = 100 - (100 / (1 + rs))
                return rsi
            
            # Calculate MACD (Moving Average Convergence Divergence)
            def calculate_macd(prices, fast=12, slow=26, signal=9):
                exp1 = prices.ewm(span=fast, adjust=False).mean()
                exp2 = prices.ewm(span=slow, adjust=False).mean()
                macd = exp1 - exp2
                signal_line = macd.ewm(span=signal, adjust=False).mean()
                histogram = macd - signal_line
                return macd, signal_line, histogram
            
            # Calculate SMA (Simple Moving Average)
            def calculate_sma(prices, period=20):
                return prices.rolling(window=period).mean()
            
            # Calculate EMA (Exponential Moving Average)
            def calculate_ema(prices, period=20):
                return prices.ewm(span=period, adjust=False).mean()
            
            # Calculate Volatility (standard deviation of returns)
            def calculate_volatility(prices, period=20):
                returns = prices.pct_change()
                return returns.rolling(window=period).std()
            
            # Ensure we have the required columns
            required_columns = ['Close', 'High', 'Low', 'Volume']
            for col in required_columns:
                if col not in df.columns:
                    logger.error("Required column '%s' not found in data", col)
                    return df
            
            # Calculate indicators
            df['RSI'] = calculate_rsi(df['Close'])
            df['MACD'], df['MACD_Signal'], df['MACD_Histogram'] = calculate_macd(df['Close'])
            df['SMA_20'] = calculate_sma(df['Close'], 20)
            df['SMA_50'] = calculate_sma(df['Close'], 50)
            df['EMA_20'] = calculate_ema(df['Close'], 20)
            df['EMA_50'] = calculate_ema(df['Close'], 50)
            df['Volatility'] = calculate_volatility(df['Close'], 20)
            
            # Calculate current values (latest row)
            latest_row = df.iloc[-1]
            
            # Prepare the result with current indicators
            result_data = {
                'stock': df['symbol'].iloc[0] if 'symbol' in df.columns else 'UNKNOWN',
                'rsi': latest_row['RSI'] if 'RSI' in latest_row else 50.0,
                'macd': latest_row['MACD'] if 'MACD' in latest_row else 0.0,
                'sma': latest_row['SMA_20'] if 'SMA_20' in latest_row else latest_row['Close'],
                'ema': latest_row['EMA_20'] if 'EMA_20' in latest_row else latest_row['Close'],
                'volume': int(latest_row['Volume']) if 'Volume' in latest_row else 0,
                'volatility': latest_row['Volatility'] if 'Volatility' in latest_row else 0.02,
                'current_price': latest_row['Close'],
                'timestamp': datetime.now()
            }
            
            logger.info("Technical indicators calculated successfully")
            return pd.DataFrame([result_data])
            
        except Exception as e:
            logger.error("Error calculating technical indicators: %s", str(e))
            return pd.DataFrame()
    
    def get_stock_info(self, symbol: str) -> Optional[Dict]:
        """
        Get basic stock information with error handling and rate limiting
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE.NS')
        
        Returns:
            Dictionary with stock information
        """
        for attempt in range(MAX_RETRIES):
            try:
                logger.info("Getting stock info for %s (attempt %d/%d)", symbol, attempt + 1, MAX_RETRIES)
                
                # Respect rate limits
                self._respect_rate_limit()
                
                ticker = yf.Ticker(symbol)
                info = ticker.info
                
                stock_info = {
                    'symbol': symbol,
                    'name': info.get('longName', symbol.replace('.NS', '')),
                    'sector': info.get('sector', 'Unknown'),
                    'industry': info.get('industry', 'Unknown'),
                    'market_cap': info.get('marketCap'),
                    'enterprise_value': info.get('enterpriseValue'),
                    'trailing_pe': info.get('trailingPE'),
                    'forward_pe': info.get('forwardPE'),
                    'peg_ratio': info.get('pegRatio'),
                    'price_to_book': info.get('priceToBook'),
                    'dividend_yield': info.get('dividendYield'),
                    'beta': info.get('beta'),
                    'fifty_two_week_high': info.get('fiftyTwoWeekHigh'),
                    'fifty_two_week_low': info.get('fiftyTwoWeekLow'),
                    'fifty_day_average': info.get('fiftyDayAverage'),
                    'two_hundred_day_average': info.get('twoHundredDayAverage'),
                    'currency': info.get('currency', 'INR'),
                    'exchange': info.get('exchange', 'NSE')
                }
                
                return stock_info
                
            except Exception as e:
                self._handle_api_error(symbol, e, "get_stock_info")
                
                if attempt < MAX_RETRIES - 1:
                    # Add jitter to avoid thundering herd
                    jitter = random.uniform(0.5, 1.5)
                    wait_time = RETRY_DELAY * (attempt + 1) * jitter
                    logger.info(f"Retrying in {wait_time:.2f} seconds...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to get stock info for {symbol} after {MAX_RETRIES} attempts")
                    return None
    
    def get_all_stocks_data(self) -> List[Dict]:
        """
        Get data for all Indian stocks with improved error handling and rate limiting
        
        Returns:
            List of dictionaries with stock data
        """
        all_data = []
        successful_stocks = []
        failed_stocks = []
        
        for symbol in self.indian_stocks:
            try:
                logger.info("Processing stock: %s", symbol)
                
                # Get historical data for technical analysis
                historical_data = self.fetch_historical_data(symbol, period='6mo')
                
                if historical_data is not None and not historical_data.empty:
                    # Calculate technical indicators
                    indicators_df = self.calculate_technical_indicators(historical_data)
                    
                    if not indicators_df.empty:
                        latest_indicators = indicators_df.iloc[0].to_dict()
                        
                        # Get real-time data
                        realtime_data = self.fetch_realtime_data(symbol)
                        
                        # Combine data
                        stock_data = {
                            **latest_indicators,
                            **realtime_data
                        } if realtime_data else latest_indicators
                        
                        all_data.append(stock_data)
                        successful_stocks.append(symbol)
                        
                        logger.info("Successfully processed %s", symbol)
                    else:
                        logger.warning("Could not calculate indicators for %s", symbol)
                        failed_stocks.append(symbol)
                else:
                    logger.warning("No historical data available for %s", symbol)
                    failed_stocks.append(symbol)
                    
            except Exception as e:
                logger.error("Error processing %s: %s", symbol, str(e))
                failed_stocks.append(symbol)
                continue
        
        # Log summary
        logger.info("Stock processing summary:")
        logger.info("- Successfully processed: %d stocks (%s)", len(successful_stocks), ', '.join(successful_stocks))
        logger.info("- Failed to process: %d stocks (%s)", len(failed_stocks), ', '.join(failed_stocks))
        logger.info("- Total data points: %d", len(all_data))
        
        return all_data
    
    def clear_cache(self):
        """Clear all cached data"""
        self.cache.clear()
        self.last_fetch_time.clear()
        logger.info("Cache cleared")
    
    def get_cache_status(self) -> Dict:
        """Get current cache status with statistics"""
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_requests * 100) if total_requests > 0 else 0
        
        return {
            'cached_symbols': list(self.cache.keys()),
            'cache_times': {symbol: time.strftime('%Y-%m-%d %H:%M:%S',
                          time.localtime(self.last_fetch_time[symbol].timestamp()))
                          for symbol in self.last_fetch_time},
            'cache_timeout': self.cache_timeout,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'total_requests': total_requests,
            'hit_rate_percent': round(hit_rate, 2),
            'cache_types': self.cache_types
        }
    
    def get_cache_statistics(self) -> Dict:
        """Get detailed cache statistics"""
        cache_by_type = {}
        
        for cache_type in self.cache_types:
            cache_by_type[cache_type] = {
                'count': len([key for key in self.cache.keys() if key.endswith(f'_{cache_type}')]),
                'symbols': [key.split('_')[0] for key in self.cache.keys() if key.endswith(f'_{cache_type}')]
            }
        
        return {
            'total_cached_items': len(self.cache),
            'cache_by_type': cache_by_type,
            'cache_efficiency': {
                'hit_rate': round((self.cache_hits / (self.cache_hits + self.cache_misses) * 100) if (self.cache_hits + self.cache_misses) > 0 else 0, 2),
                'cache_hits': self.cache_hits,
                'cache_misses': self.cache_misses
            }
        }


# Utility functions for database operations
def save_stock_data_to_database(stock_data: List[Dict], db_path: str = 'stock_signals.db'):
    """
    Save stock data to SQLite database
    
    Args:
        stock_data: List of stock data dictionaries
        db_path: Path to SQLite database
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create table if it doesn't exist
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
                current_price REAL,
                change REAL,
                change_percent REAL,
                timestamp DATETIME NOT NULL,
                company_name TEXT,
                market_cap REAL,
                sector TEXT,
                industry TEXT
            )
        ''')
        
        # Insert or replace data
        for data in stock_data:
            cursor.execute('''
                INSERT OR REPLACE INTO stock_data 
                (stock, rsi, macd, sma, ema, volume, volatility, current_price, 
                 change, change_percent, timestamp, company_name, market_cap, sector, industry)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data.get('stock', 'UNKNOWN'),
                data.get('rsi', 50.0),
                data.get('macd', 0.0),
                data.get('sma', 0.0),
                data.get('ema', 0.0),
                data.get('volume', 0),
                data.get('volatility', 0.02),
                data.get('current_price', 0.0),
                data.get('change', 0.0),
                data.get('change_percent', 0.0),
                data.get('timestamp', datetime.now()),
                data.get('company_name', ''),
                data.get('market_cap', 0.0),
                data.get('sector', ''),
                data.get('industry', '')
            ))
        
        conn.commit()
        logger.info("Saved %d stock records to database", len(stock_data))
        
    except Exception as e:
        logger.error("Error saving stock data to database: %s", str(e))
    finally:
        conn.close()


if __name__ == "__main__":
    # Test the data fetcher
    fetcher = StockDataFetcher()
    
    # Test with one stock
    print("Testing with RELIANCE.NS...")
    data = fetcher.fetch_historical_data('RELIANCE.NS', period='1mo')
    
    if data is not None:
        print(f"Retrieved {len(data)} rows of data")
        indicators = fetcher.calculate_technical_indicators(data)
        print("Technical indicators calculated:")
        print(indicators.tail())
    
    # Test real-time data
    print("\nTesting real-time data...")
    realtime = fetcher.fetch_realtime_data('RELIANCE.NS')
    if realtime:
        print(f"Current price: ₹{realtime['current_price']:.2f}")
        print(f"Change: {realtime['change']:.2f} ({realtime['change_percent']:.2f}%)")
    
    # Test stock info
    print("\nTesting stock info...")
    info = fetcher.get_stock_info('RELIANCE.NS')
    if info:
        print(f"Company: {info['name']}")
        print(f"Sector: {info['sector']}")
        print(f"Market Cap: ₹{info['market_cap']:,.0f}")