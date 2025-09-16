#amadeus_flights.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

AMADEUS_API_KEY = os.getenv("AMADEUS_API_KEY")
AMADEUS_API_SECRET = os.getenv("AMADEUS_API_SECRET")

def get_access_token():
    """Get Amadeus OAuth token"""
    try:
        url = "https://test.api.amadeus.com/v1/security/oauth2/token"
        payload = {
            "grant_type": "client_credentials",
            "client_id": AMADEUS_API_KEY,
            "client_secret": AMADEUS_API_SECRET
        }
        response = requests.post(url, data=payload)
        if response.status_code != 200:
            raise Exception(f"Failed to get access token: {response.text}")
        return response.json()["access_token"]
    except Exception as e:
        raise Exception(f"Token error: {str(e)}")

def search_flights(origin, destination, date, max_results=3):
    """Search flights using Amadeus API"""
    try:
        if not AMADEUS_API_KEY or not AMADEUS_API_SECRET:
            return {"data": [], "message": "Amadeus API credentials not configured"}
        
        token = get_access_token()
        url = "https://test.api.amadeus.com/v2/shopping/flight-offers"
        headers = {"Authorization": f"Bearer {token}"}
        params = {
            "originLocationCode": origin,
            "destinationLocationCode": destination,
            "departureDate": date,
            "adults": 1,
            "max": max_results
        }
        response = requests.get(url, headers=headers, params=params)
        
        if response.status_code != 200:
            return {"data": [], "error": f"Flight search failed: {response.text}"}
        
        return response.json()
    except Exception as e:
        return {"data": [], "error": f"Flight search error: {str(e)}"}

def format_flights(data):
    """Format flight results for display"""
    try:
        # Handle error cases
        if "error" in data:
            return [f"Error: {data['error']}"]
        
        if "message" in data:
            return [f"Info: {data['message']}"]
        
        flights = data.get("data", [])
        if not flights:
            return ["No flights found for your search criteria."]
        
        dictionaries = data.get("dictionaries", {})
        carriers = dictionaries.get("carriers", {})
        aircrafts = dictionaries.get("aircraft", {})

        formatted = []
        for i, flight in enumerate(flights[:5]):  # Limit to 5 results
            try:
                itinerary = flight["itineraries"][0]
                segments = itinerary["segments"]

                flight_info = []
                for segment in segments:
                    departure = segment["departure"]["iataCode"]
                    dep_time = segment["departure"]["at"].split("T")[1][:5]  # Extract time only
                    arrival = segment["arrival"]["iataCode"]
                    arr_time = segment["arrival"]["at"].split("T")[1][:5]  # Extract time only
                    carrier = carriers.get(segment["carrierCode"], segment["carrierCode"])
                    aircraft = aircrafts.get(segment["aircraft"]["code"], segment["aircraft"]["code"])
                    
                    flight_info.append(f"{departure} {dep_time} → {arrival} {arr_time}")

                price = flight["price"]["total"]
                currency = flight["price"]["currency"]
                
                # Calculate duration
                duration = itinerary.get("duration", "").replace("PT", "").replace("H", "h ").replace("M", "m")

                formatted_flight = f"Flight {i+1}: {' | '.join(flight_info)} | Duration: {duration} | Price: {price} {currency}"
                formatted.append(formatted_flight)
                
            except KeyError as e:
                formatted.append(f"Flight {i+1}: Data incomplete - {str(e)}")
                
        return formatted
    except Exception as e:
        return [f"Error formatting flights: {str(e)}"]
    

    
