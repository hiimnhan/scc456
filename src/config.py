from autogen_core.models import ModelInfo
from dotenv import load_dotenv
import os

load_dotenv()

MODEL_CONFIG = {
    "model": "gpt-4o-mini",
    "api_key": os.environ["OPENAI_API_KEY"],
    "model_info": ModelInfo(
        vision=True,
        function_calling=True,
        json_output=True,
        family="unknown",
        structured_output=True,
    ),
}
NUM_C_AGENTS = 3  # majority agents
NUM_N_AGENTS = 1  # minority agents
NUM_MOD_AGENTS = 1
MAX_DISCUSSION_ROUNDS = 3
