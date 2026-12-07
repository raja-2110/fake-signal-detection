import requests
import json

def test_ai_endpoints():
    """Test the new AI endpoints"""
    
    base_url = "http://127.0.0.1:5000"
    
    print("=== Testing AI Integration ===\n")
    
    # Test 1: Check if server is running with AI features
    print("1. Testing server with AI features...")
    try:
        response = requests.get(f"{base_url}/")
        if response.status_code == 200:
            print("[OK] Server running with AI integration")
        else:
            print(f"[ERROR] Server returned status: {response.status_code}")
            return
    except requests.exceptions.ConnectionError:
        print("[ERROR] Server not running. Start with: python app.py")
        return
    
    # Test 2: Test AI Sentiment Analysis endpoint
    print("\n2. Testing AI Sentiment Analysis endpoint...")
    try:
        response = requests.get(f"{base_url}/api/ai-sentiment/RELIANCE.NS")
        print(f"   Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("[OK] AI Sentiment endpoint working!")
            print(f"   Stock: {data.get('stock')}")
            print(f"   Analysis length: {len(data.get('ai_sentiment', ''))}")
        elif response.status_code == 500:
            error_data = response.json()
            if 'GEMINI_API_KEY' in error_data.get('error', ''):
                print("[INFO] AI endpoint structure working - needs API key")
            else:
                print(f"[ERROR] {error_data.get('error')}")
        else:
            print(f"[ERROR] Unexpected status: {response.status_code}")
            
    except Exception as e:
        print(f"[ERROR] Request failed: {e}")
    
    # Test 3: Test AI Report endpoint
    print("\n3. Testing AI Market Report endpoint...")
    try:
        response = requests.get(f"{base_url}/api/ai-report/TCS.NS")
        print(f"   Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("[OK] AI Report endpoint working!")
            print(f"   Report type: {data.get('report_type')}")
        elif response.status_code == 500:
            error_data = response.json()
            if 'GEMINI_API_KEY' in error_data.get('error', ''):
                print("[INFO] AI endpoint structure working - needs API key")
            else:
                print(f"[ERROR] {error_data.get('error')}")
                
    except Exception as e:
        print(f"[ERROR] Request failed: {e}")
    
    # Test 4: Test AI Risk Assessment endpoint
    print("\n4. Testing AI Risk Assessment endpoint...")
    try:
        response = requests.get(f"{base_url}/api/ai-risk/INFY.NS")
        print(f"   Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("[OK] AI Risk endpoint working!")
            print(f"   Risk level: {data.get('risk_level')}")
        elif response.status_code == 500:
            error_data = response.json()
            if 'GEMINI_API_KEY' in error_data.get('error', ''):
                print("[INFO] AI endpoint structure working - needs API key")
            else:
                print(f"[ERROR] {error_data.get('error')}")
                
    except Exception as e:
        print(f"[ERROR] Request failed: {e}")
    
    print("\n=== AI Integration Testing Complete ===")
    print("\nTo enable full AI functionality:")
    print("1. Get a free Google Gemini API key from: https://makersuite.google.com/app/apikey")
    print("2. Update .env file: GEMINI_API_KEY=your_actual_api_key_here")
    print("3. Restart the Flask application")

if __name__ == "__main__":
    test_ai_endpoints()