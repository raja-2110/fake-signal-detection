import requests
import json

def test_api():
    """Test the Flask API endpoints"""
    
    base_url = "http://127.0.0.1:5000"
    
    print("=== Testing Fake Signal Detection API ===\n")
    
    # Test data for prediction
    test_data = {
        "stock": "RELIANCE.NS",
        "rsi": 45.5,
        "macd": -0.12,
        "sma": 2450.5,
        "ema": 2460.0,
        "volume": 1500000,
        "volatility": 0.03
    }
    
    try:
        # Test 1: Check if server is running
        print("1. Testing server connectivity...")
        response = requests.get(f"{base_url}/")
        if response.status_code == 200:
            print("[OK] Server is running and accessible")
        else:
            print(f"[ERROR] Server returned status code: {response.status_code}")
            return
        
        # Test 2: Test prediction endpoint
        print("\n2. Testing prediction endpoint...")
        response = requests.post(
            f"{base_url}/predict",
            headers={"Content-Type": "application/json"},
            json=test_data
        )
        
        if response.status_code == 200:
            result = response.json()
            print("[OK] Prediction API working successfully!")
            print(f"   Stock: {result['stock']}")
            print(f"   Prediction: {result['prediction']}")
            print(f"   Confidence: {result['confidence']:.3f}")
        else:
            print(f"[ERROR] Prediction API failed with status: {response.status_code}")
            print(f"   Response: {response.text}")
        
        # Test 3: Test stocks endpoint
        print("\n3. Testing stocks list endpoint...")
        response = requests.get(f"{base_url}/api/stocks")
        
        if response.status_code == 200:
            stocks = response.json()
            print("[OK] Stocks API working successfully!")
            print(f"   Available stocks: {len(stocks['stocks'])}")
            print(f"   Sample stocks: {stocks['stocks'][:3]}")
        else:
            print(f"[ERROR] Stocks API failed with status: {response.status_code}")
        
        # Test 4: Test specific stock endpoint
        print("\n4. Testing specific stock endpoint...")
        response = requests.get(f"{base_url}/api/stock/RELIANCE.NS")
        
        if response.status_code == 200:
            stock_data = response.json()
            print("[OK] Stock details API working successfully!")
            print(f"   Data points returned: {len(stock_data['stock_data'])}")
        else:
            print(f"[ERROR] Stock details API failed with status: {response.status_code}")
        
        print("\n=== API Testing Complete ===")
        
    except requests.exceptions.ConnectionError:
        print("[ERROR] Cannot connect to the server. Make sure Flask app is running:")
        print("   Run: python app.py")
    except Exception as e:
        print(f"[ERROR] Error during testing: {str(e)}")

if __name__ == "__main__":
    test_api()