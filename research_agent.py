# research_agent.py
import os
from dotenv import load_dotenv
from google import genai
from typing import Optional

load_dotenv()

class ResearchAgent:
    """
    Research agent using Gemini via google-genai SDK.
    """
    def __init__(self, model_name: str = "gemini-2.5-flash", api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not found. Set GEMINI_API_KEY in .env or pass directly.")
        
        self.client = genai.Client(api_key=self.api_key)
        self.model_name = model_name

    def research_topic(self, prompt: str, max_retries: int = 3) -> str:
        attempts = 0
        while attempts < max_retries:
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt
                )
                if hasattr(response, "text") and response.text:
                    return response.text.strip()
                return "Received no output text."
            except Exception as e:
                attempts += 1
                if attempts == max_retries:
                    return f"Failed after {max_retries} attempts. Error: {e}"

# ✅ Helper function for streamlit_app.py
def get_destination_info(city: str) -> str:
    """
    Get AI-generated destination insights for a given city.
    """
    agent = ResearchAgent()
    prompt = f"Provide a concise, engaging travel guide for {city}. \
               Include cultural highlights, top attractions, and local tips."
    return agent.research_topic(prompt)

# Debug mode (run standalone)
if __name__ == "__main__":
    try:
        city = "Thailand"
        result = get_destination_info(city)
        print(f"Research Results for {city}:\n{result}")
    except Exception as e:
        print(f"Initialization error: {e}")