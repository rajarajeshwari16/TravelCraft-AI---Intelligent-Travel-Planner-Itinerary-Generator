#coordinator_agent.py
from agents.weather_agent import get_weather
from agents.budget_agent import convert_currency
from agents.accommodation_agent import search_hotels
from agents.activity_agent import search_activities


def plan_trip(city, budget, from_currency, to_currency):
    """Plan a trip by gathering weather, activities, hotels, and budget conversion."""
    weather = get_weather(city)
    activities = search_activities(city)
    hotels = search_hotels(city)
    budget_conversion = convert_currency(budget, from_currency, to_currency)

    # Format activities
    activity_list = []
    if activities and isinstance(activities, list):
        for i, activity in enumerate(activities[:5]):
            title = activity.get("title") or activity.get("name", "Unknown Activity")
            rating = activity.get("rating", "N/A")
            address = activity.get("address", "No address")
            activity_list.append(f"{i+1}. {title} - {address} (Rating: {rating})")

    # Format hotels
    hotel_list = []
    if hotels and isinstance(hotels, list):
        for i, hotel in enumerate(hotels[:5]):
            name = hotel.get("name", "Unknown Hotel")
            address = hotel.get("address", "No address")
            hotel_list.append(f"{i+1}. {name} - {address}")

    return {
        "weather": weather,
        "activities": activity_list,
        "hotels": hotel_list,
        "converted_budget": budget_conversion,
    }


if __name__ == "__main__":
    city = input("Enter city for your trip: ")
    budget = float(input("Enter your budget: "))
    from_currency = input("Enter your budget currency (e.g., USD): ").upper()
    to_currency = input("Enter currency to convert to (e.g., EUR): ").upper()

    trip = plan_trip(city, budget, from_currency, to_currency)

    # Weather
    weather = trip["weather"]
    print("\n🌤️ Weather:")
    if "error" in weather:
        print("Error fetching weather:", weather["error"])
    else:
        print(f"{weather['description']} in {weather['city']}, {weather['country']}")
        print(f"Temperature: {weather['temperature']}°C (Feels like: {weather['feels_like']}°C)")
        print(f"Humidity: {weather['humidity']}%, Wind: {weather['wind_speed']} m/s")

    # Activities
    print("\n🎯 Top Activities:")
    for activity in trip["activities"]:
        print(activity)

    # Hotels
    print("\n🏨 Recommended Hotels:")
    for hotel in trip["hotels"]:
        print(hotel)

    # Budget Conversion
    conv = trip["converted_budget"]
    print("\n💰 Budget Conversion:")
    if isinstance(conv, tuple) and len(conv) == 2:
        converted_amount, rate = conv
        print(f"{budget} {from_currency} = {converted_amount} {to_currency} (Rate: {rate})")
    else:
        # fallback for errors
        print("Error converting budget:", conv)
