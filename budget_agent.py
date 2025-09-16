#budget_agent.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

# You can use a free API like exchangerate-api.com or fixer.io
EXCHANGE_API_KEY = os.getenv("EXCHANGE_API_KEY")  # Optional

def convert_currency(amount, from_currency, to_currency):
    """Convert currency with real exchange rates"""
    
    # If same currency, return original amount
    if from_currency == to_currency:
        return [amount, 1.0]
    
    try:
        # Try to get real exchange rates (if you have API key)
        if EXCHANGE_API_KEY:
            url = f"https://v6.exchangerate-api.com/v6/{EXCHANGE_API_KEY}/pair/{from_currency}/{to_currency}"
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            if data.get("result") == "success":
                rate = data.get("conversion_rate")
                converted_amount = amount * rate
                return [round(converted_amount, 2), round(rate, 4)]
        
        # Fallback to mock rates if API fails or no key
        return get_mock_conversion(amount, from_currency, to_currency)
        
    except Exception as e:
        print(f"Currency API error: {e}")
        return get_mock_conversion(amount, from_currency, to_currency)

def get_mock_conversion(amount, from_currency, to_currency):
    """Fallback currency conversion with mock rates"""
    # Mock exchange rates (base: USD)
    rates = {
        "USD": 1.0,
        "EUR": 0.85,
        "GBP": 0.73,
        "INR": 83.12,
        "CAD": 1.36,
        "AUD": 1.52,
        "JPY": 149.50,
        "AED": 3.67,
        "SGD": 1.34,
        "THB": 35.20,
        "KRW": 1320.00,
        "MXN": 17.80,
        "TRY": 27.50,
        "ARS": 350.00,
        "EGP": 30.85,
        "SEK": 10.60,
        "CHF": 0.88,
        "CZK": 22.40,
        "HUF": 360.00,
        "PLN": 4.05
    }
    
    try:
        # Convert to USD first, then to target currency
        if from_currency in rates and to_currency in rates:
            usd_amount = amount / rates[from_currency]
            converted_amount = usd_amount * rates[to_currency]
            exchange_rate = rates[to_currency] / rates[from_currency]
            
            return [round(converted_amount, 2), round(exchange_rate, 4)]
        else:
            # If currencies not in our list, use approximate conversion
            return [round(amount * 0.85, 2), 0.85]
            
    except Exception as e:
        print(f"Mock conversion error: {e}")
        return [round(amount * 0.85, 2), 0.85]