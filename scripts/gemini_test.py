import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"

# 1. text call
r = client.models.generate_content(model=MODEL, contents="Say hello in 5 words.")
print("TEXT:", r.text)

# 2. image call
with open("samples/black.jpg", "rb") as f:
    img = f.read()

r = client.models.generate_content(
    model=MODEL,
    contents=[
        types.Part.from_bytes(data=img, mime_type="image/jpeg"),
        "Describe this image in one sentence.",
    ],
)
print("IMAGE:", r.text)
