# config.py
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

print(f"[config] .env path: {ENV_PATH}")

load_dotenv(ENV_PATH)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

print("[config] OPENAI_API_KEY present?", bool(OPENAI_API_KEY))

if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY not set. Check that .env exists in the project folder and contains:\n"
        "OPENAI_API_KEY=sk-..."
    )

# Global OpenAI client for Whisper / TTS if we need it
openai_client = OpenAI(api_key=OPENAI_API_KEY)

MODEL_NAME = "gpt-4o-mini"  # or "gpt-4.1" if your account has it
