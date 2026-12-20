import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
if not key:
    raise SystemExit("GEMINI_API_KEY nahi mili. .env file check kariye.")

client = genai.Client(api_key=key)

EMBED_MODEL = "gemini-embedding-001"
resp = client.models.embed_content(
    model=EMBED_MODEL,
    contents=["Ye ek test sentence hai."],
    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
)
vec = resp.embeddings[0].values
print("Model:", EMBED_MODEL)
print("Vector length:", len(vec))
print("Pehle 3 numbers:", vec[:3])