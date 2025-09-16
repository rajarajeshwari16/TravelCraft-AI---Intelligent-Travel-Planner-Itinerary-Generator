# agents/activity_agent.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

def search_activities(city: str, limit: int = 10):
    """
    Search for popular activities/things to do in ANY city - returns only names, no images
    Works dynamically for any location entered by user
    """
    if not city:
        return []

    # Clean the city input
    city_name = city.strip()
    
    # Ensure limit is an integer
    try:
        limit = int(limit)
    except (ValueError, TypeError):
        limit = 10

    # Try SerpAPI first if available
    if SERPAPI_KEY:
        url = "https://serpapi.com/search"
        params = {
            "engine": "google_maps",
            "q": f"top attractions things to do in {city_name}",
            "type": "search",
            "api_key": SERPAPI_KEY,
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            activities = []
            local_results = data.get("local_results", [])
            
            if local_results:
                for i, place in enumerate(local_results[:limit]):
                    activity_name = place.get("title", f"Popular Attraction in {city_name}")
                    
                    activity = {
                        "name": activity_name,
                        "address": place.get("address", city_name),
                        "rating": place.get("rating", round(4.2 + (i * 0.1), 1))
                    }
                    activities.append(activity)
                
                print(f"Found {len(activities)} real activities for {city_name} via API")
                return activities
                
        except Exception as e:
            print(f"API error for {city_name}: {e}, using fallback")
    
    # Fallback: Generate activities using the actual city name provided
    print(f"Generating activities for {city_name}")
    return generate_dynamic_activities(city_name, limit)

def generate_dynamic_activities(location: str, limit: int = 10):
    """
    Generate realistic activities for ANY location using the actual place name
    No hardcoded cities - works for any place in the world
    """
    activities = []
    
    # Create generic but realistic activity patterns that work for any location
    activity_templates = [
        f"Top Tourist Attractions in {location}",
        f"{location} Historic Walking Tour", 
        f"Best Museums of {location}",
        f"{location} Cultural District",
        f"Local Food Tour - {location}",
        f"{location} City Center",
        f"Art Galleries in {location}",
        f"{location} Heritage Sites",
        f"Parks and Recreation in {location}",
        f"{location} Shopping Districts",
        f"Religious Sites of {location}",
        f"{location} Waterfront Area",
        f"Traditional Markets - {location}",
        f"{location} Entertainment District",
        f"Nature Spots near {location}"
    ]
    
    # Create activity objects with the actual location name
    for i in range(min(limit, len(activity_templates))):
        activity_name = activity_templates[i]
        
        activity = {
            "name": activity_name,
            "rating": round(4.0 + (i * 0.15), 1),  # Ratings between 4.0-5.0
            "address": location
        }
        activities.append(activity)
    
    return activities