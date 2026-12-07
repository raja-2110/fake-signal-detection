from flask import Flask, render_template, request, jsonify
import sqlite3
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import plotly.utils
import json
from datetime import datetime
import os
from dotenv import load_dotenv
import google.generativeai as genai
import requests
from data_fetcher import StockDataFetcher

# Load environment variables
load_dotenv()

# Configure Gemini AI
api_key = os.getenv('GEMINI_API_KEY')
gemini_available = False

if api_key and api_key != 'your_gemini_api_key_here':
    try:
        genai.configure(api_key=api_key)
        gemini_model = genai.GenerativeModel('gemini-pro')
        # Test the model with a simple prompt
        test_response = gemini_model.generate_content("Hello")
        gemini_available = True
        print("Google Gemini AI configured and tested successfully!")
    except Exception as e:
        gemini_model = None
        gemini_available = False
        print(f"Gemini AI test failed: {e}")
        print("AI features will run in demo mode.")
else:
    gemini_model = None
    gemini_available = False
    print("Gemini API key not configured. AI features will show demo mode.")

app = Flask(__name__)

# Load trained ML model and scaler
try:
    ml_model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("ML Model and scaler loaded successfully!")
except FileNotFoundError:
    print("Model files not found. Please run 'python train_model.py' first.")
    ml_model = None
    scaler = None

def get_db_connection():
    """Get database connection"""
    conn = sqlite3.connect('stock_signals.db')
    conn.row_factory = sqlite3.Row
    return conn

def get_stock_data():
    """Fetch real-time stock data from Yahoo Finance API"""
    try:
        data_fetcher = StockDataFetcher()
        
        # Get data for all Indian stocks
        all_stocks_data = data_fetcher.get_all_stocks_data()
        
        if not all_stocks_data:
            print("Warning: No stock data fetched from API")
            # Fallback to database if API fails
            return get_fallback_stock_data()
        
        # Convert to list of dictionaries for compatibility
        stock_data_list = []
        for i, stock_info in enumerate(all_stocks_data):
            stock_data_list.append({
                'id': i + 1,
                'stock': stock_info.get('stock', 'UNKNOWN'),
                'rsi': stock_info.get('rsi', 50.0),
                'macd': stock_info.get('macd', 0.0),
                'sma': stock_info.get('sma', 0.0),
                'ema': stock_info.get('ema', 0.0),
                'volume': stock_info.get('volume', 0),
                'volatility': stock_info.get('volatility', 0.02),
                'label': stock_info.get('label', 'Unknown'),
                'timestamp': stock_info.get('timestamp', datetime.now()),
                'current_price': stock_info.get('current_price', 0.0),
                'change': stock_info.get('change', 0.0),
                'change_percent': stock_info.get('change_percent', 0.0),
                'company_name': stock_info.get('company_name', ''),
                'market_cap': stock_info.get('market_cap', 0.0),
                'sector': stock_info.get('sector', ''),
                'industry': stock_info.get('industry', '')
            })
        
        print(f"Fetched real-time data for {len(stock_data_list)} stocks")
        return stock_data_list
        
    except Exception as e:
        print(f"Error fetching real-time data: {str(e)}")
        # Fallback to database if API fails
        return get_fallback_stock_data()

def get_fallback_stock_data():
    """Fallback function to get stock data from database"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT * FROM stock_data
        ORDER BY timestamp DESC
        LIMIT 100
    ''')
    data = cursor.fetchall()
    conn.close()
    return data

def create_stock_chart(stock_data):
    """Create Plotly chart for stock signals"""
    if not stock_data:
        return json.dumps({})
    
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame([dict(row) for row in stock_data])
    
    # Create traces for different stocks
    fig = go.Figure()
    
    stocks = df['stock'].unique()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    for i, stock in enumerate(stocks[:5]):  # Show top 5 stocks
        stock_df = df[df['stock'] == stock].head(20)  # Latest 20 points per stock
        
        # Separate real and fake signals
        real_signals = stock_df[stock_df['label'] == 'Real Signal']
        fake_signals = stock_df[stock_df['label'] == 'Fake Signal']
        
        # Add real signals
        if not real_signals.empty:
            fig.add_trace(go.Scatter(
                x=real_signals['timestamp'],
                y=real_signals['sma'],
                mode='markers',
                name=f'{stock} - Real Signal ✅',
                marker=dict(
                    color='green',
                    size=10,
                    symbol='circle'
                ),
                hovertemplate=f'<b>{stock}</b><br>' +
                             'Price: ₹%{y:.2f}<br>' +
                             'RSI: %{customdata[0]:.2f}<br>' +
                             'MACD: %{customdata[1]:.3f}<br>' +
                             'Signal: Real ✅<br>' +
                             '<extra></extra>',
                customdata=real_signals[['rsi', 'macd']].values
            ))
        
        # Add fake signals
        if not fake_signals.empty:
            fig.add_trace(go.Scatter(
                x=fake_signals['timestamp'],
                y=fake_signals['sma'],
                mode='markers',
                name=f'{stock} - Fake Signal ❌',
                marker=dict(
                    color='red',
                    size=10,
                    symbol='x'
                ),
                hovertemplate=f'<b>{stock}</b><br>' +
                             'Price: ₹%{y:.2f}<br>' +
                             'RSI: %{customdata[0]:.2f}<br>' +
                             'MACD: %{customdata[1]:.3f}<br>' +
                             'Signal: Fake ❌<br>' +
                             '<extra></extra>',
                customdata=fake_signals[['rsi', 'macd']].values
            ))
    
    fig.update_layout(
        title='Indian Stock Market - AI Signal Detection',
        xaxis_title='Date',
        yaxis_title='Stock Price (₹)',
        hovermode='closest',
        height=500,
        showlegend=True,
        template='plotly_white'
    )
    
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

@app.route('/')
def home():
    """Home page"""
    return render_template('home.html')

@app.route('/dashboard')
def dashboard():
    """Dashboard page with stock data and predictions"""
    stock_data = get_stock_data()
    
    # Create chart
    chart_json = create_stock_chart(stock_data)
    
    # Get summary statistics
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Count signals by type
    cursor.execute('SELECT label, COUNT(*) as count FROM stock_data GROUP BY label')
    signal_counts = dict(cursor.fetchall())
    
    # Get stock counts
    cursor.execute('SELECT stock, COUNT(*) as count FROM stock_data GROUP BY stock ORDER BY count DESC LIMIT 5')
    stock_counts = cursor.fetchall()
    
    conn.close()
    
    return render_template('dashboard.html', 
                         chart_json=chart_json,
                         signal_counts=signal_counts,
                         stock_counts=stock_counts,
                         total_signals=len(stock_data))

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for predictions using real-time data"""
    if not ml_model or not scaler:
        return jsonify({
            'error': 'ML Model not loaded. Please run train_model.py first.'
        }), 500
    
    try:
        # Get JSON data
        data = request.get_json()
        
        # If stock symbol is provided, fetch real-time data
        if 'stock' in data:
            data_fetcher = StockDataFetcher()
            
            # Fetch real-time data for the specified stock
            historical_data = data_fetcher.fetch_historical_data(data['stock'], period='1mo')
            
            if historical_data is not None and not historical_data.empty:
                # Calculate technical indicators
                indicators_df = data_fetcher.calculate_technical_indicators(historical_data)
                
                if not indicators_df.empty:
                    latest_indicators = indicators_df.iloc[0].to_dict()
                    
                    # Use real-time indicators for prediction
                    features = np.array([[
                        latest_indicators['rsi'],
                        latest_indicators['macd'],
                        latest_indicators['sma'],
                        latest_indicators['ema'],
                        latest_indicators['volume'],
                        latest_indicators['volatility']
                    ]])
                    
                    # Scale features
                    features_scaled = scaler.transform(features)
                    
                    # Make prediction
                    prediction = ml_model.predict(features_scaled)[0]
                    confidence = max(ml_model.predict_proba(features_scaled)[0])
                    
                    # Save prediction to database
                    conn = get_db_connection()
                    cursor = conn.cursor()
                    cursor.execute('''
                        INSERT INTO predictions (stock, prediction, confidence)
                        VALUES (?, ?, ?)
                    ''', (data['stock'], prediction, confidence))
                    conn.commit()
                    conn.close()
                    
                    return jsonify({
                        'stock': data['stock'],
                        'prediction': prediction,
                        'confidence': round(confidence, 3),
                        'real_time_data': {
                            'rsi': latest_indicators['rsi'],
                            'macd': latest_indicators['macd'],
                            'sma': latest_indicators['sma'],
                            'ema': latest_indicators['ema'],
                            'volume': latest_indicators['volume'],
                            'volatility': latest_indicators['volatility'],
                            'current_price': latest_indicators.get('current_price', 0),
                            'timestamp': latest_indicators.get('timestamp', datetime.now())
                        }
                    })
        
        # Fallback to manual data if no stock symbol or API fails
        required_fields = ['stock', 'rsi', 'macd', 'sma', 'ema', 'volume', 'volatility']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Prepare features for prediction
        features = np.array([[
            data['rsi'],
            data['macd'],
            data['sma'],
            data['ema'],
            data['volume'],
            data['volatility']
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = ml_model.predict(features_scaled)[0]
        confidence = max(ml_model.predict_proba(features_scaled)[0])
        
        # Save prediction to database
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO predictions (stock, prediction, confidence)
            VALUES (?, ?, ?)
        ''', (data['stock'], prediction, confidence))
        conn.commit()
        conn.close()
        
        return jsonify({
            'stock': data['stock'],
            'prediction': prediction,
            'confidence': round(confidence, 3),
            'note': 'Using manual input data (real-time API failed)'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stocks')
def get_stocks():
    """API endpoint to get available stocks"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT DISTINCT stock FROM stock_data ORDER BY stock')
    stocks = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    return jsonify({'stocks': stocks})

@app.route('/api/stock/<stock_symbol>')
def get_stock_details(stock_symbol):
    """API endpoint to get details for a specific stock"""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT * FROM stock_data 
        WHERE stock = ? 
        ORDER BY timestamp DESC 
        LIMIT 10
    ''', (stock_symbol,))
    data = cursor.fetchall()
    conn.close()
    
    if not data:
        return jsonify({'error': 'Stock not found'}), 404
    
    # Convert to list of dictionaries
    stock_data = []
    for i, row in enumerate(data):
        stock_data.append({
            'id': i + 1,  # Generate sequential ID since table doesn't have auto-increment ID
            'stock': row['stock'],
            'rsi': row['rsi'],
            'macd': row['macd'],
            'sma': row['sma'],
            'ema': row['ema'],
            'volume': row['volume'],
            'volatility': row['volatility'],
            'label': row['label'],
            'timestamp': row['timestamp']
        })
    
    return jsonify({'stock_data': stock_data})

# AI-powered endpoints using Google Gemini

@app.route('/api/ai-sentiment/<stock_symbol>')
def ai_sentiment_analysis(stock_symbol):
    """AI-powered sentiment analysis using Gemini with real-time data"""
    try:
        # Fetch real-time data
        data_fetcher = StockDataFetcher()
        historical_data = data_fetcher.fetch_historical_data(stock_symbol, period='1mo')
        
        if historical_data is None or historical_data.empty:
            # Fallback to database
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM stock_data
                WHERE stock = ?
                ORDER BY timestamp DESC
                LIMIT 1
            ''', (stock_symbol,))
            stock_data = cursor.fetchone()
            conn.close()
            
            if not stock_data:
                return jsonify({'error': 'Stock data not found'}), 404
        else:
            # Calculate technical indicators from real-time data
            indicators_df = data_fetcher.calculate_technical_indicators(historical_data)
            if indicators_df.empty:
                return jsonify({'error': 'Could not calculate technical indicators'}), 500
            
            stock_data = indicators_df.iloc[0].to_dict()
        
        # Check if Gemini AI is available
        if not gemini_available:
            # Demo mode response
            demo_sentiment = generate_demo_sentiment(stock_symbol, stock_data)
            return jsonify({
                'stock': stock_symbol,
                'ai_sentiment': demo_sentiment,
                'technical_data': {
                    'rsi': stock_data['rsi'],
                    'macd': stock_data['macd'],
                    'current_signal': stock_data['label']
                },
                'timestamp': datetime.now().isoformat(),
                'mode': 'demo'
            })
        
        # Get news data (mock for now, can integrate with NewsAPI)
        news_headlines = get_mock_news(stock_symbol)
        
        prompt = f"""
        Analyze market sentiment for {stock_symbol} stock:
        
        Current Technical Data:
        - RSI: {stock_data['rsi']} (overbought >70, oversold <30)
        - MACD: {stock_data['macd']} (momentum indicator)
        - SMA: ₹{stock_data['sma']} (price trend)
        - EMA: ₹{stock_data['ema']} (recent price trend)
        - Volume: {stock_data['volume']} (trading activity)
        - Volatility: {stock_data['volatility']} (price stability)
        - Current Signal: {stock_data['label']}
        
        Recent News Headlines: {news_headlines}
        
        Provide a comprehensive sentiment analysis with:
        1. Overall sentiment (Positive/Negative/Neutral)
        2. Key factors influencing sentiment
        3. Short-term outlook (1-7 days)
        4. Risk factors to watch
        5. Confidence level in analysis
        
        Keep response concise and actionable for traders.
        """
        
        response = gemini_model.generate_content(prompt)
        
        return jsonify({
            'stock': stock_symbol,
            'ai_sentiment': response.text,
            'technical_data': {
                'rsi': stock_data['rsi'],
                'macd': stock_data['macd'],
                'current_signal': stock_data['label']
            },
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': f'AI analysis failed: {str(e)}'}), 500

@app.route('/api/ai-report/<stock_symbol>')
def ai_market_report(stock_symbol):
    """Generate comprehensive AI market report using Gemini with real-time data"""
    try:
        # Fetch real-time data
        data_fetcher = StockDataFetcher()
        historical_data = data_fetcher.fetch_historical_data(stock_symbol, period='3mo')
        
        if historical_data is None or historical_data.empty:
            # Fallback to database
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM stock_data
                WHERE stock = ?
                ORDER BY timestamp DESC
                LIMIT 5
            ''', (stock_symbol,))
            recent_data = cursor.fetchall()
            conn.close()
            
            if not recent_data:
                return jsonify({'error': 'Stock data not found'}), 404
            
            latest = recent_data[0]
        else:
            # Calculate technical indicators from real-time data
            indicators_df = data_fetcher.calculate_technical_indicators(historical_data)
            if indicators_df.empty:
                return jsonify({'error': 'Could not calculate technical indicators'}), 500
            
            # Get latest 5 data points for trend analysis
            recent_data = []
            for i in range(min(5, len(indicators_df))):
                recent_data.append(indicators_df.iloc[i].to_dict())
            
            latest = indicators_df.iloc[0].to_dict()
        
        # Check if Gemini AI is available
        if not gemini_available:
            # Demo mode response
            demo_report = generate_demo_report(stock_symbol, latest)
            return jsonify({
                'stock': stock_symbol,
                'report': demo_report,
                'data_points': len(recent_data),
                'generated_at': datetime.now().isoformat(),
                'report_type': 'Demo Market Analysis',
                'mode': 'demo'
            })
        
        prompt = f"""
        Generate a professional market analysis report for {stock_symbol}:
        
        TECHNICAL ANALYSIS:
        - Current RSI: {latest['rsi']}
        - MACD: {latest['macd']}
        - Price Levels: SMA ₹{latest['sma']}, EMA ₹{latest['ema']}
        - Volume: {latest['volume']}
        - Volatility: {latest['volatility']}
        - ML Signal Classification: {latest['label']}
        
        COMPANY CONTEXT:
        {get_company_info(stock_symbol)}
        
        Please provide:
        
        ## EXECUTIVE SUMMARY
        Brief overview of current position
        
        ## TECHNICAL ANALYSIS
        Detailed analysis of indicators
        
        ## RISK ASSESSMENT
        Key risks and opportunities
        
        ## TRADING RECOMMENDATIONS
        Specific actionable advice
        
        ## PRICE TARGETS
        Support and resistance levels
        
        ## CONCLUSION
        Overall outlook and key points
        
        Format as a professional report suitable for investors.
        """
        
        response = gemini_model.generate_content(prompt)
        
        return jsonify({
            'stock': stock_symbol,
            'report': response.text,
            'data_points': len(recent_data),
            'generated_at': datetime.now().isoformat(),
            'report_type': 'AI-Generated Market Analysis'
        })
        
    except Exception as e:
        return jsonify({'error': f'Report generation failed: {str(e)}'}), 500

@app.route('/api/ai-risk/<stock_symbol>')
def ai_risk_assessment(stock_symbol):
    """AI-powered risk assessment using Gemini with real-time data"""
    try:
        # Fetch real-time data
        data_fetcher = StockDataFetcher()
        historical_data = data_fetcher.fetch_historical_data(stock_symbol, period='1mo')
        
        if historical_data is None or historical_data.empty:
            # Fallback to database
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM stock_data
                WHERE stock = ?
                ORDER BY timestamp DESC
                LIMIT 3
            ''', (stock_symbol,))
            stock_data = cursor.fetchall()
            conn.close()
            
            if not stock_data:
                return jsonify({'error': 'Stock data not found'}), 404
            
            latest = stock_data[0]
        else:
            # Calculate technical indicators from real-time data
            indicators_df = data_fetcher.calculate_technical_indicators(historical_data)
            if indicators_df.empty:
                return jsonify({'error': 'Could not calculate technical indicators'}), 500
            
            # Get latest 3 data points for trend analysis
            stock_data = []
            for i in range(min(3, len(indicators_df))):
                stock_data.append(indicators_df.iloc[i].to_dict())
            
            latest = indicators_df.iloc[0].to_dict()
        
        # Check if Gemini AI is available
        if not gemini_available:
            # Demo mode response
            demo_risk = generate_demo_risk(stock_symbol, latest)
            risk_level = extract_risk_level_from_text(demo_risk)
            return jsonify({
                'stock': stock_symbol,
                'risk_assessment': demo_risk,
                'risk_level': risk_level,
                'technical_indicators': {
                    'rsi': latest['rsi'],
                    'volatility': latest['volatility'],
                    'ml_signal': latest['label']
                },
                'assessment_date': datetime.now().isoformat(),
                'mode': 'demo'
            })
        
        prompt = f"""
        Conduct a comprehensive risk assessment for {stock_symbol}:
        
        CURRENT POSITION:
        - RSI: {latest['rsi']} (Risk: High if >80 or <20)
        - MACD: {latest['macd']} (Momentum risk indicator)
        - Volatility: {latest['volatility']} (Price stability risk)
        - Volume: {latest['volume']} (Liquidity risk)
        - ML Signal: {latest['label']} (Algorithm assessment)
        
        MARKET CONTEXT:
        - Stock: {stock_symbol}
        - Sector: {get_sector_info(stock_symbol)}
        
        Provide detailed risk analysis:
        
        ## RISK LEVEL: [LOW/MEDIUM/HIGH]
        
        ## TECHNICAL RISKS:
        - Overbought/oversold conditions
        - Momentum divergence
        - Volume concerns
        
        ## MARKET RISKS:
        - Sector-specific risks
        - Market correlation risks
        - Liquidity risks
        
        ## RISK MITIGATION:
        - Position sizing recommendations
        - Stop-loss levels
        - Diversification advice
        
        ## RISK SCORE: X/10
        
        ## KEY MONITORING POINTS:
        Critical levels to watch
        
        Be specific and actionable for risk management.
        """
        
        response = gemini_model.generate_content(prompt)
        
        # Extract risk level from response
        risk_level = extract_risk_level_from_text(response.text)
        
        return jsonify({
            'stock': stock_symbol,
            'risk_assessment': response.text,
            'risk_level': risk_level,
            'technical_indicators': {
                'rsi': latest['rsi'],
                'volatility': latest['volatility'],
                'ml_signal': latest['label']
            },
            'assessment_date': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': f'Risk assessment failed: {str(e)}'}), 500

# Helper functions for AI endpoints

def get_mock_news(stock_symbol):
    """Generate mock news headlines for demo (replace with NewsAPI integration)"""
    company_name = stock_symbol.replace('.NS', '').replace('BANK', ' Bank')
    mock_headlines = [
        f"{company_name} reports strong quarterly earnings",
        f"Market analysts upgrade {company_name} stock rating",
        f"{company_name} announces new strategic partnership",
        f"Indian stock market shows positive momentum",
        f"{company_name} stock shows technical breakout pattern"
    ]
    return " | ".join(mock_headlines)

def get_company_info(stock_symbol):
    """Get basic company information"""
    company_info = {
        'RELIANCE.NS': 'Reliance Industries - Oil, petrochemicals, telecommunications',
        'TCS.NS': 'Tata Consultancy Services - IT services and consulting',
        'INFY.NS': 'Infosys Limited - IT services and business consulting',
        'HDFCBANK.NS': 'HDFC Bank - Private sector banking and financial services',
        'ICICIBANK.NS': 'ICICI Bank - Banking and financial services',
        'HINDUNILVR.NS': 'Hindustan Unilever - Consumer goods and personal care',
        'ITC.NS': 'ITC Limited - Tobacco, hotels, paperboards, packaging',
        'SBIN.NS': 'State Bank of India - Public sector banking',
        'BHARTIARTL.NS': 'Bharti Airtel - Telecommunications services',
        'KOTAKBANK.NS': 'Kotak Mahindra Bank - Banking and financial services'
    }
    return company_info.get(stock_symbol, 'Indian listed company')

def get_sector_info(stock_symbol):
    """Get sector information for risk assessment"""
    sectors = {
        'RELIANCE.NS': 'Energy & Petrochemicals',
        'TCS.NS': 'Information Technology',
        'INFY.NS': 'Information Technology',
        'HDFCBANK.NS': 'Banking & Financial Services',
        'ICICIBANK.NS': 'Banking & Financial Services',
        'HINDUNILVR.NS': 'Consumer Goods',
        'ITC.NS': 'Consumer Goods',
        'SBIN.NS': 'Banking & Financial Services',
        'BHARTIARTL.NS': 'Telecommunications',
        'KOTAKBANK.NS': 'Banking & Financial Services'
    }
    return sectors.get(stock_symbol, 'General')

def extract_risk_level_from_text(text):
    """Extract risk level from AI response"""
    text_upper = text.upper()
    if 'HIGH' in text_upper and 'RISK' in text_upper:
        return 'HIGH'
    elif 'LOW' in text_upper and 'RISK' in text_upper:
        return 'LOW'
    elif 'MEDIUM' in text_upper or 'MODERATE' in text_upper:
        return 'MEDIUM'
    else:
        return 'MEDIUM'  # Default

def generate_demo_sentiment(stock_symbol, stock_data):
    """Generate demo sentiment analysis when AI is not available"""
    company_name = get_company_info(stock_symbol).split(' - ')[0]
    
    # Basic sentiment based on technical indicators
    rsi = stock_data['rsi']
    macd = stock_data['macd']
    volatility = stock_data['volatility']
    
    if rsi > 70:
        sentiment = "NEGATIVE"
        outlook = "Bearish - Stock appears overbought"
    elif rsi < 30:
        sentiment = "POSITIVE"
        outlook = "Bullish - Stock appears oversold, potential buying opportunity"
    else:
        sentiment = "NEUTRAL"
        outlook = "Sideways - Stock in neutral territory"
    
    return f"""## DEMO MODE - AI SENTIMENT ANALYSIS

**Overall Sentiment: {sentiment}**

**Key Technical Factors:**
- RSI at {rsi:.1f} indicates {outlook.lower()}
- MACD at {macd:.3f} shows {'positive' if macd > 0 else 'negative'} momentum
- Volatility at {volatility:.3f} suggests {'high' if volatility > 0.04 else 'moderate'} price stability
- ML Classification: {stock_data['label']}

**Short-term Outlook (1-7 days):**
{outlook}

**Risk Factors to Watch:**
- Monitor RSI for overbought/oversold conditions
- Watch for MACD crossovers
- Volume confirmation needed for trend continuation

**Confidence Level:** 75% (Demo Mode)

*Note: This is a demo analysis. For full AI-powered insights, configure your Gemini API key.*"""

def generate_demo_report(stock_symbol, stock_data):
    """Generate demo market report when AI is not available"""
    company_name = get_company_info(stock_symbol).split(' - ')[0]
    sector = get_sector_info(stock_symbol)
    
    return f"""## DEMO MODE - MARKET ANALYSIS REPORT

### EXECUTIVE SUMMARY
{company_name} ({stock_symbol}) shows current technical position with RSI at {stock_data['rsi']:.1f} and MACD at {stock_data['macd']:.3f}. Our ML model classifies the current signal as "{stock_data['label']}".

### TECHNICAL ANALYSIS
- **RSI ({stock_data['rsi']:.1f})**: {'Overbought territory' if stock_data['rsi'] > 70 else 'Oversold territory' if stock_data['rsi'] < 30 else 'Neutral range'}
- **MACD ({stock_data['macd']:.3f})**: {'Bullish momentum' if stock_data['macd'] > 0 else 'Bearish momentum'}
- **Price Levels**: SMA ₹{stock_data['sma']:.2f}, EMA ₹{stock_data['ema']:.2f}
- **Volume**: {stock_data['volume']:,} shares
- **Volatility**: {stock_data['volatility']:.3f} ({'High' if stock_data['volatility'] > 0.04 else 'Moderate'})

### RISK ASSESSMENT
- **Technical Risk**: {'High' if stock_data['rsi'] > 80 or stock_data['rsi'] < 20 else 'Medium' if stock_data['volatility'] > 0.04 else 'Low'}
- **Sector Risk**: {sector} sector exposure
- **Liquidity Risk**: {'Low' if stock_data['volume'] > 1000000 else 'Medium'}

### TRADING RECOMMENDATIONS
- **Position**: {'Reduce exposure' if stock_data['rsi'] > 70 else 'Consider accumulation' if stock_data['rsi'] < 30 else 'Hold current position'}
- **Stop Loss**: Consider ₹{stock_data['sma'] * 0.95:.2f} level
- **Target**: Monitor ₹{stock_data['ema'] * 1.05:.2f} resistance

### CONCLUSION
{company_name} presents a {'cautious' if stock_data['volatility'] > 0.04 else 'moderate'} investment opportunity based on current technical indicators.

*Note: This is a demo report. For comprehensive AI analysis, configure your Gemini API key.*"""

def generate_demo_risk(stock_symbol, stock_data):
    """Generate demo risk assessment when AI is not available"""
    rsi = stock_data['rsi']
    volatility = stock_data['volatility']
    
    # Determine risk level
    if rsi > 80 or rsi < 20 or volatility > 0.05:
        risk_level = "HIGH"
        risk_score = 8
    elif rsi > 70 or rsi < 30 or volatility > 0.03:
        risk_level = "MEDIUM"
        risk_score = 5
    else:
        risk_level = "LOW"
        risk_score = 3
    
    return f"""## DEMO MODE - RISK ASSESSMENT

## RISK LEVEL: {risk_level}

## TECHNICAL RISKS:
- RSI at {rsi:.1f}: {'Extreme overbought' if rsi > 80 else 'Overbought' if rsi > 70 else 'Extreme oversold' if rsi < 20 else 'Oversold' if rsi < 30 else 'Normal range'}
- Volatility at {volatility:.3f}: {'High risk' if volatility > 0.04 else 'Moderate risk'}
- MACD momentum: {'Bearish divergence risk' if stock_data['macd'] < -1 else 'Bullish momentum' if stock_data['macd'] > 1 else 'Neutral momentum'}

## MARKET RISKS:
- Sector: {get_sector_info(stock_symbol)} sector exposure
- Liquidity: {'Adequate' if stock_data['volume'] > 1000000 else 'Limited'} trading volume
- Market correlation: Indian market dependency

## RISK MITIGATION:
- Position sizing: {'Reduce to 1-2%' if risk_level == 'HIGH' else 'Standard 3-5%' if risk_level == 'MEDIUM' else 'Up to 7%'} of portfolio
- Stop-loss: ₹{stock_data['sma'] * 0.92:.2f} (8% below SMA)
- Diversification: Maintain sector limits

## RISK SCORE: {risk_score}/10

## KEY MONITORING POINTS:
- RSI crossing {'80' if rsi > 70 else '70'} (overbought) or {'20' if rsi < 30 else '30'} (oversold)
- Volume below {stock_data['volume'] // 2:,} shares
- Volatility exceeding {volatility * 1.5:.3f}

*Note: This is a demo assessment. For comprehensive AI risk analysis, configure your Gemini API key.*"""

if __name__ == '__main__':
    print("Starting AI-Enhanced Fake Signal Detection Web App...")
    print("Make sure you have:")
    print("1. Run 'python train_model.py' first!")
    print("2. Set GEMINI_API_KEY in .env file")
    print("3. Installed new dependencies: pip install -r requirements.txt")
    print("Visit: http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)