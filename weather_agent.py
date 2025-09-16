# agents/weather_agent.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

def get_weather(city):
    """
    Fetch ONLY weather data for a city - NO ACTIVITIES
    Returns clean weather information only
    """
    
    # Validate input
    if not city or not city.strip():
        return {
            "error": "City name required",
            "temp": None,
            "conditions": "No City Provided",
            "humidity": None,
            "wind_speed": None,
            "visibility": None
        }
    
    # Check if API key exists
    if not OPENWEATHER_API_KEY:
        print("ERROR: OPENWEATHER_API_KEY not found in environment variables")
        return {
            "error": "API key missing - Add OPENWEATHER_API_KEY to .env file",
            "temp": None,
            "conditions": "Configuration Error",
            "humidity": None,
            "wind_speed": None,
            "visibility": None
        }
    
    city = city.strip()
    url = "http://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city, 
        "appid": OPENWEATHER_API_KEY, 
        "units": "metric"
    }

    try:
        print(f"Fetching weather for: {city}")
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Check if API returned an error
        if "cod" in data and str(data["cod"]) != "200":
            error_msg = data.get('message', 'City not found')
            print(f"Weather API error: {error_msg}")
            return {
                "error": f"Weather API: {error_msg}",
                "temp": None,
                "conditions": "Not Available",
                "humidity": None,
                "wind_speed": None,
                "visibility": None
            }

        # Safely extract weather data
        main_data = data.get("main", {})
        weather_list = data.get("weather", [])
        wind_data = data.get("wind", {})
        
        # Validate required fields exist
        if not main_data:
            raise ValueError("No temperature data received")
        if not weather_list:
            raise ValueError("No weather condition data received")

        # Build clean weather response
        weather_info = {
            "error": None,
            "temp": main_data.get("temp"),
            "conditions": weather_list[0].get("description", "Unknown").title(),
            "humidity": main_data.get("humidity"),
            "wind_speed": round(wind_data.get("speed", 0) * 3.6, 1),  # m/s to km/h
            "visibility": round(data.get("visibility", 10000) / 1000, 1),  # meters to km
            "city_name": data.get("name", city),
            "country": data.get("sys", {}).get("country", "")
        }
        
        print(f"✅ Weather data successfully retrieved for {city}")
        return weather_info
        
    except requests.exceptions.Timeout:
        print(f"❌ Weather API timeout for {city}")
        return {
            "error": "Weather service timeout - try again",
            "temp": None,
            "conditions": "Timeout Error",
            "humidity": None,
            "wind_speed": None,
            "visibility": None
        }
        
    except requests.exceptions.ConnectionError:
        print(f"❌ Weather API connection error for {city}")
        return {
            "error": "No internet connection",
            "temp": None,
            "conditions": "Connection Error",
            "humidity": None,
            "wind_speed": None,
            "visibility": None
        }
        
    except requests.exceptions.RequestException as e:
        print(f"❌ Weather API network error for {city}: {e}")
        return {
            "error": f"Network error: {str(e)[:50]}",
            "temp": None,
            "conditions": "Network Error",
            "humidity": None,
            "wind_speed": None,
            "visibility": None
        }
        
    except (ValueError, KeyError) as e:
        print(f"❌ Weather data parsing error for {city}: {e}")
        return {
            "error": f"Data parsing error: {str(e)[:50]}",
            "temp": None,
            "conditions": "Data Error",
            "humidity": None,
            "wind_speed": None,
            "visibility": None
        }
        
    except Exception as e:
        print(f"❌ Unexpected weather error for {city}: {e}")
        return {
            "error": f"System error: {str(e)[:50]}",
            "temp": None,
            "conditions": "System Error",
            "humidity": None,
            "wind_speed": None,
            "visibility": None
        }

def get_weather_forecast(city, days=5):
    """
    Optional: Get weather forecast for multiple days
    """
    if not OPENWEATHER_API_KEY:
        return {"error": "API key missing"}
    
    url = "http://api.openweathermap.org/data/2.5/forecast"
    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
        "cnt": days * 8  # 8 forecasts per day (3-hour intervals)
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if "cod" in data and str(data["cod"]) != "200":
            return {"error": data.get('message', 'Forecast not available')}
        
        forecasts = []
        forecast_list = data.get("list", [])
        
        for item in forecast_list[::8]:  # Take every 8th item (daily)
            forecast = {
                "date": item.get("dt_txt", "").split(" ")[0],
                "temp": item.get("main", {}).get("temp"),
                "conditions": item.get("weather", [{}])[0].get("description", "").title(),
                "humidity": item.get("main", {}).get("humidity")
            }
            forecasts.append(forecast)
        
        return {"error": None, "forecasts": forecasts}
        
    except Exception as e:
        return {"error": f"Forecast error: {str(e)[:50]}"}

# Test function
if __name__ == "__main__":
    # Test the weather function
    test_city = "London"
    result = get_weather(test_city)
    print(f"Weather test for {test_city}:")
    print(result)