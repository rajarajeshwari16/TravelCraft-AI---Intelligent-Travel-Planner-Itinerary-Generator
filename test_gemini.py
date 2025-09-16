#test_gemini.py
import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load .env file
load_dotenv()

# Configure Gemini with API key
api_key = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=api_key)

# Create a simple test request
model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content("Hello Gemini! Write me a one-sentence motivational quote.")
print(response.text)
