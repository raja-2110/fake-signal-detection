# Fake Signal Detection on Indian Stock Market Using AI + ML

A comprehensive AI and Machine Learning powered web application that detects fake trading signals in the Indian Stock Market using real-time Yahoo Finance API data. Built with Python, Flask, Scikit-learn, Google Gemini AI, and Plotly for visualization.

## 🚀 Features

- **Real-Time Data**: Fetches live stock data from Yahoo Finance API for Indian stocks
- **ML-Powered Detection**: Random Forest machine learning model trained on real historical data
- **AI-Enhanced Analysis**: Google Gemini AI for sentiment analysis, market reports, and risk assessment
- **Indian Stock Focus**: Specifically designed for NSE stocks (RELIANCE, TCS, INFY, etc.)
- **Interactive Dashboard**: Real-time visualization of stock signals with Plotly charts
- **RESTful API**: Ready for integration with n8n automation workflows
- **Technical Analysis**: Analyzes RSI, MACD, SMA, EMA, Volume, and Volatility from real data
- **Web Interface**: Clean, responsive Bootstrap-based UI with AI features
- **Smart Caching**: Implements intelligent caching to reduce API calls and improve performance
- **Error Handling**: Robust error handling with rate limiting and retry mechanisms

## 📋 Technical Stack

- **Backend**: Python 3.8+, Flask
- **Machine Learning**: Scikit-learn (Random Forest)
- **AI Integration**: Google Gemini AI (Free API)
- **Database**: SQLite (lightweight for prototype)
- **Visualization**: Plotly.js, Chart.js
- **Frontend**: HTML5, CSS3, Bootstrap 5, JavaScript
- **Integration**: RESTful API endpoints for n8n

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Step 1: Clone/Download the Project

```bash
# If using git
git clone <repository-url>
cd fake-signal-detection

# Or download and extract the project files
```

### Step 2: Install Dependencies

```bash
# Install required Python packages
pip install -r requirements.txt
```

### Step 3: Configure AI API Keys

```bash
# Edit .env file and add your API keys
GEMINI_API_KEY=your_gemini_api_key_here
NEWS_API_KEY=your_news_api_key_here
```

**Get Free API Keys:**
- **Google Gemini AI**: https://makersuite.google.com/app/apikey (Free tier available)
- **NewsAPI** (optional): https://newsapi.org/register (Free tier: 1000 requests/month)

### Step 4: Generate Training Data and Train Model

```bash
# Run the training script to fetch real historical data and train the ML model
python train_model.py
```

This will create:
- `stock_signals.db` - SQLite database with real historical Indian stock data from Yahoo Finance
- `model.pkl` - Trained Random Forest model on real market data
- `scaler.pkl` - Feature scaler for preprocessing

### Step 5: Start the Web Application

```bash
# Start the Flask development server
python app.py
```

The application will be available at: **http://127.0.0.1:5000**

## 📊 Usage

### Web Interface

1. **Home Page** (`/`): Introduction and API documentation
2. **Dashboard** (`/dashboard`): Interactive charts and stock analysis
3. **API Testing**: Built-in form to test predictions

### API Endpoints

#### 1. Get Prediction

**Endpoint**: `POST /predict`

**Request Body**:
```json
{
  "stock": "RELIANCE.NS",
  "rsi": 45.5,
  "macd": -0.12,
  "sma": 2450.5,
  "ema": 2460.0,
  "volume": 1500000,
  "volatility": 0.03
}
```

**Response**:
```json
{
  "stock": "RELIANCE.NS",
  "prediction": "Fake Signal",
  "confidence": 0.82
}
```

#### 2. Get Available Stocks

**Endpoint**: `GET /api/stocks`

**Response**:
```json
{
  "stocks": ["RELIANCE.NS", "TCS.NS", "INFY.NS", ...]
}
```

#### 3. Get Stock Details

**Endpoint**: `GET /api/stock/<stock_symbol>`

**Response**:
```json
{
  "stock_data": [
    {
      "id": 1,
      "stock": "RELIANCE.NS",
      "rsi": 45.5,
      "macd": -0.12,
      "sma": 2450.5,
      "ema": 2460.0,
      "volume": 1500000,
      "volatility": 0.03,
      "label": "Real Signal",
      "timestamp": "2024-01-15 10:30:00"
    }
  ]
}
```

#### 4. AI Sentiment Analysis

**Endpoint**: `GET /api/ai-sentiment/<stock_symbol>`

**Response**:
```json
{
  "stock": "RELIANCE.NS",
  "ai_sentiment": "Overall sentiment: POSITIVE\n\nKey factors:\n- Strong RSI indicates healthy momentum\n- MACD shows positive trend...",
  "technical_data": {
    "rsi": 45.5,
    "macd": -0.12,
    "current_signal": "Real Signal"
  },
  "timestamp": "2024-01-15T10:30:00"
}
```

#### 5. AI Market Report

**Endpoint**: `GET /api/ai-report/<stock_symbol>`

**Response**:
```json
{
  "stock": "RELIANCE.NS",
  "report": "## EXECUTIVE SUMMARY\nReliance Industries shows strong technical position...",
  "data_points": 5,
  "generated_at": "2024-01-15T10:30:00",
  "report_type": "AI-Generated Market Analysis"
}
```

#### 6. AI Risk Assessment

**Endpoint**: `GET /api/ai-risk/<stock_symbol>`

**Response**:
```json
{
  "stock": "RELIANCE.NS",
  "risk_assessment": "## RISK LEVEL: MEDIUM\n\n## TECHNICAL RISKS:\n- Current RSI at safe levels...",
  "risk_level": "MEDIUM",
  "technical_indicators": {
    "rsi": 45.5,
    "volatility": 0.03,
    "ml_signal": "Real Signal"
  },
  "assessment_date": "2024-01-15T10:30:00"
}
```

## 🔧 n8n Integration

The API is designed for easy integration with n8n automation workflows:

### Example n8n Workflow

1. **HTTP Request Node**: Configure to call `/predict` endpoint
2. **Set Headers**: `Content-Type: application/json`
3. **Request Body**: Include stock technical indicators
4. **Process Response**: Use the prediction result for further automation

### Sample n8n HTTP Request Configuration

```json
{
  "method": "POST",
  "url": "http://127.0.0.1:5000/predict",
  "headers": {
    "Content-Type": "application/json"
  },
  "body": {
    "stock": "{{$json.stock}}",
    "rsi": "{{$json.rsi}}",
    "macd": "{{$json.macd}}",
    "sma": "{{$json.sma}}",
    "ema": "{{$json.ema}}",
    "volume": "{{$json.volume}}",
    "volatility": "{{$json.volatility}}"
  }
}
```

## 📈 Technical Indicators Explained

### Price-Based Indicators
- **SMA (Simple Moving Average)**: Average price over a specific period
- **EMA (Exponential Moving Average)**: Weighted average giving more importance to recent prices
- **Volatility**: Measure of price movement intensity

### Momentum Indicators
- **RSI (Relative Strength Index)**: Measures overbought/oversold conditions (0-100)
- **MACD**: Shows relationship between two moving averages
- **Volume**: Number of shares traded

## 🗂️ Project Structure

```
fake-signal-detection/
├── app.py                 # Flask web application
├── train_model.py         # ML model training script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── model.pkl             # Trained ML model (generated)
├── scaler.pkl            # Feature scaler (generated)
├── stock_signals.db      # SQLite database (generated)
├── templates/            # HTML templates
│   ├── base.html         # Base template
│   ├── home.html         # Home page
│   └── dashboard.html    # Dashboard page
└── static/               # Static files
    └── css/
        └── style.css     # Custom CSS styles
```

## 🔄 Data Flow

1. **Real-Time Data Fetching**: `data_fetcher.py` fetches live stock data from Yahoo Finance API
2. **Historical Data Collection**: `train_model.py` collects real historical data for model training
3. **Feature Engineering**: Technical indicators calculated from real market data
4. **Model Training**: Random Forest classifier trained on real historical data
5. **Web Interface**: Flask serves HTML pages and API endpoints with real-time data
6. **Prediction**: Live predictions using current market data via trained model
7. **Visualization**: Plotly charts display real-time stock signals and analysis
8. **Smart Caching**: Intelligent caching reduces API calls while maintaining data freshness

## 🎯 Model Performance

The Random Forest model analyzes the following features:
- RSI (Relative Strength Index)
- MACD (Moving Average Convergence Divergence)
- SMA (Simple Moving Average)
- EMA (Exponential Moving Average)
- Volume
- Volatility

**Signal Classification Logic**:
- **Real Signal**: Consistent technical indicators supporting the signal
- **Fake Signal**: Conflicting indicators or unusual market conditions

## 🚀 Future Enhancements

### Phase 1 (Current - Real-Time Data Prototype)
- ✅ Real-time Yahoo Finance API integration
- ✅ ML model trained on historical data
- ✅ Web interface with live data
- ✅ API endpoints with error handling
- ✅ Smart caching system
- ✅ Rate limiting and retry mechanisms

### Phase 2 (Production Ready)
- [ ] Advanced ML models (LSTM, XGBoost)
- [ ] Real-time data streaming
- [ ] User authentication and authorization
- [ ] Historical backtesting framework
- [ ] Multi-exchange support (BSE, NSE)
- [ ] Portfolio management features

### Phase 3 (Advanced Features)
- [ ] Multi-timeframe analysis
- [ ] News sentiment analysis integration
- [ ] Advanced charting tools with technical indicators
- [ ] Mobile app with push notifications
- [ ] Email/SMS alerts for trading signals
- [ ] Social trading features

## 🛡️ Security Considerations

For production deployment:
- Enable Flask security features
- Add input validation and sanitization
- Implement rate limiting
- Use environment variables for configuration
- Add authentication and authorization
- Enable HTTPS

## 🐛 Troubleshooting

### Common Issues

1. **Model files not found**
   ```
   Solution: Run `python train_model.py` first to fetch real historical data and train the model
   ```

2. **Port already in use**
   ```
   Solution: Change port in app.py or kill existing process
   ```

3. **Database connection error**
   ```
   Solution: Ensure stock_signals.db exists (run train_model.py)
   ```

4. **Missing dependencies**
   ```
   Solution: Run `pip install -r requirements.txt`
   ```

5. **Yahoo Finance API errors**
   ```
   Solution: Check internet connection. The system implements retry logic and caching.
   If issues persist, try running again after a few minutes.
   ```

6. **Rate limiting issues**
   ```
   Solution: The system includes rate limiting and retry mechanisms.
   If you encounter many errors, wait a few minutes before trying again.
   ```

### Debug Mode

To enable debug mode, modify `app.py`:
```python
app.run(debug=True, host='127.0.0.1', port=5000)
```

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure Python 3.8+ is being used
4. Check that all required files are generated

## 📄 License

This project is created as a prototype for educational and demonstration purposes.

## 🙏 Acknowledgments

- **Yahoo Finance** for providing real-time stock market data
- **NSE India** for stock market structure reference
- **Scikit-learn** for machine learning capabilities
- **Plotly** for interactive visualizations
- **Flask** for web framework
- **Bootstrap** for responsive UI components
- **yfinance** library for seamless Yahoo Finance API integration

---

**Ready to detect fake signals using real-time data from the Indian Stock Market! 🇮🇳📈**