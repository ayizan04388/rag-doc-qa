import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
if not key:
    raise SystemExit("GEMINI_API_KEY nahi mili. .env file check kariye.")

client = genai.Client(api_key=key)

MODEL = "gemini-3.5-flash-lite"
resp = client.models.generate_content(
    model=MODEL,
    contents="Say hello in one short sentence.",
)
print("Gemini ka jawab:", resp.text)