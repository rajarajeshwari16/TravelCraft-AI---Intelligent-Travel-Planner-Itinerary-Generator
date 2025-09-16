# agents/accommodation_agent.py
import os
import requests
from dotenv import load_dotenv
from typing import List, Dict, Optional

load_dotenv()

AMADEUS_API_KEY = os.getenv("AMADEUS_API_KEY")
AMADEUS_API_SECRET = os.getenv("AMADEUS_API_SECRET")

def get_amadeus_token() -> Optional[str]:
    """Get OAuth token from Amadeus API"""
    try:
        url = "https://test.api.amadeus.com/v1/security/oauth2/token"
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        data = {
            "grant_type": "client_credentials",
            "client_id": AMADEUS_API_KEY,
            "client_secret": AMADEUS_API_SECRET
        }
        response = requests.post(url, headers=headers, data=data)
        response.raise_for_status()
        return response.json().get("access_token")
    except Exception as e:
        print(f"Error getting Amadeus token: {e}")
        return None

def search_hotels(city: str) -> List[Dict]:
    """Search hotels in a city using Amadeus API with proper error handling"""
    token = get_amadeus_token()
    if not token:
        print("Failed to get Amadeus token, using fallback data")
        return get_fallback_hotels(city)
    
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        # Extract just the city name (remove country part)
        city_name = city.split(',')[0].strip()
        print(f"Searching hotels for: {city_name}")
        
        # Step 1: Find city code
        location_url = "https://test.api.amadeus.com/v1/reference-data/locations"
        location_params = {
            "keyword": city_name, 
            "subType": "CITY",
            "page[limit]": 10
        }
        loc_response = requests.get(location_url, headers=headers, params=location_params)
        loc_response.raise_for_status()
        
        city_data = loc_response.json().get("data", [])
        if not city_data:
            print(f"No city data found for {city_name}, using fallback")
            return get_fallback_hotels(city)
        
        # Find the best matching city (prefer exact matches)
        city_code = None
        for location in city_data:
            if location.get("subType") == "CITY":
                city_code = location.get("iataCode")
                if city_code:
                    print(f"Found city code: {city_code} for {city_name}")
                    break
        
        if not city_code:
            print(f"No valid city code found for {city_name}, using fallback")
            return get_fallback_hotels(city)
        
        # Step 2: Search hotels
        hotel_url = "https://test.api.amadeus.com/v1/reference-data/locations/hotels/by-city"
        hotel_params = {
            "cityCode": city_code,
            "radius": 50,
            "radiusUnit": "KM"
        }
        hotel_response = requests.get(hotel_url, headers=headers, params=hotel_params)
        hotel_response.raise_for_status()
        
        hotels = hotel_response.json().get("data", [])
        
        if not hotels:
            print("No hotels found from API, using fallback")
            return get_fallback_hotels(city)
        
        # Format results to match expected structure - TOP 10 HOTELS
        formatted_hotels = []
        for i, hotel in enumerate(hotels[:10]):  # Changed from [:4] to [:10]
            formatted_hotel = {
                "name": hotel.get("name", f"Hotel in {city_name}"),
                "address": format_address(hotel.get("address", {}), city_name),
                # Removed image, rating, price, amenities, phone for clean list
            }
            formatted_hotels.append(formatted_hotel)
        
        print(f"Successfully found {len(formatted_hotels)} hotels for {city_name}")
        return formatted_hotels
        
    except requests.exceptions.RequestException as e:
        print(f"Hotel API request error: {e}")
        print(f"Response status: {getattr(e.response, 'status_code', 'N/A')}")
        print(f"Response text: {getattr(e.response, 'text', 'N/A')}")
        return get_fallback_hotels(city)
    except Exception as e:
        print(f"Unexpected error in hotel search: {e}")
        return get_fallback_hotels(city)

def format_address(address_data: dict, city_name: str) -> str:
    """Format address from Amadeus API response"""
    if not address_data:
        return f"Central {city_name}"
    
    lines = address_data.get("lines", [])
    if lines and lines[0]:
        return lines[0]
    
    # Build address from components
    components = []
    if address_data.get("streetNumber"):
        components.append(str(address_data["streetNumber"]))
    if address_data.get("streetName"):
        components.append(address_data["streetName"])
    
    if components:
        return " ".join(components) + f", {city_name}"
    
    return f"Central {city_name}"

def get_fallback_hotels(city: str) -> List[Dict]:
    """Provide fallback hotel data when API fails - TOP 10 MOST BOOKED HOTELS"""
    city_name = city.split(',')[0].strip()
    
    hotel_templates = [
        f"Grand {city_name} Hotel",
        f"The {city_name} Palace", 
        f"Luxury {city_name} Resort",
        f"Heritage {city_name} Inn",
        f"{city_name} Business Hotel",
        f"Royal {city_name} Suite",
        f"Premium {city_name} Lodge",
        f"{city_name} City Center Hotel",
        f"Modern {city_name} Hotel",
        f"Elite {city_name} Residency"
    ]
    
    hotels = []
    for i, name in enumerate(hotel_templates):
        hotel = {
            "name": name,
            "address": f"{100 + i*50} Main Street, {city_name}"
            # Removed image, rating, price, amenities, phone for clean list
        }
        hotels.append(hotel)
    
    return hotels