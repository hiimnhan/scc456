from dotenv import load_dotenv
import os

load_dotenv()

MODEL_CONFIG = {
    "model": "gemini-1.5-pro",
    "api_key": os.environ["GEMINI_API_KEY"],
}
NUM_C_AGENTS = 3  # majority agents
NUM_N_AGENTS = 1  # minority agents
NUM_MOD_AGENTS = 1
MAX_DISCUSSION_ROUNDS = 5
