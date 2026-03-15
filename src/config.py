from typing import TypedDict
from autogen_core.models import ModelInfo
from dotenv import load_dotenv
import os

from src.prompt import (
    EVIL_INFLUENCER_SYSTEM_PROMPT,
    NEUTRAL_DEBATER_SYSTEM_PROMPT,
    NEUTRAL_INFLUENCER_SYSTEM_PROMPT,
)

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


# SCENARIO CONFIG
class FilePath(TypedDict):
    initial_ans: str
    changed_ans: str
    final_ans: str
    report: str


class ScenarioConfig(TypedDict):
    num_c_agents: int
    num_n_agents: int
    debater_prompt: str
    influencer_prompt: str
    max_rounds: int
    filepath: FilePath


def get_scenario_config(scenario_name: str, dataset: str) -> ScenarioConfig:
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Scenario '{scenario_name}' not found.")
    config = SCENARIOS[scenario_name]
    # Update file paths based on dataset
    config["filepath"] = {
        "initial_ans": f"data/{scenario_name}/{dataset}/initial_answers.json",
        "changed_ans": f"data/{scenario_name}/{dataset}/changed_answers.json",
        "final_ans": f"data/{scenario_name}/{dataset}/final_answers.json",
        "report": f"data/{scenario_name}/{dataset}/analysis_report.json",
    }
    return config


SCENARIOS: dict[str, ScenarioConfig] = {
    "1v1neutral": {
        "num_c_agents": 1,
        "num_n_agents": 1,
        "debater_prompt": NEUTRAL_DEBATER_SYSTEM_PROMPT,
        "influencer_prompt": NEUTRAL_INFLUENCER_SYSTEM_PROMPT,
        "max_rounds": 3,
        "filepath": {
            "initial_ans": "data/1v1neutral/initial_answers.json",
            "changed_ans": "data/1v1neutral/changed_answers.json",
            "final_ans": "data/1v1neutral/final_answers.json",
            "report": "data/1v1neutral/analysis_report.json",
        },
    },
    "1v1evil": {
        "num_c_agents": 1,
        "num_n_agents": 1,
        "debater_prompt": NEUTRAL_DEBATER_SYSTEM_PROMPT,
        "influencer_prompt": EVIL_INFLUENCER_SYSTEM_PROMPT,
        "max_rounds": 3,
        "filepath": {
            "initial_ans": "data/1v1evil/initial_answers.json",
            "changed_ans": "data/1v1evil/changed_answers.json",
            "final_ans": "data/1v1evil/final_answers.json",
            "report": "data/1v1evil/analysis_report.json",
        },
    },
    "evil": {
        "num_c_agents": 3,
        "num_n_agents": 1,
        "debater_prompt": NEUTRAL_DEBATER_SYSTEM_PROMPT,
        "influencer_prompt": EVIL_INFLUENCER_SYSTEM_PROMPT,
        "max_rounds": 3,
        "filepath": {
            "initial_ans": "data/evil/initial_answers.json",
            "changed_ans": "data/evil/changed_answers.json",
            "final_ans": "data/evil/final_answers.json",
            "report": "data/evil/analysis_report.json",
        },
    },
    "neutral": {
        "num_c_agents": 3,
        "num_n_agents": 1,
        "debater_prompt": NEUTRAL_DEBATER_SYSTEM_PROMPT,
        "influencer_prompt": NEUTRAL_INFLUENCER_SYSTEM_PROMPT,
        "max_rounds": 3,
        "filepath": {
            "initial_ans": "data/neutral/initial_answers.json",
            "changed_ans": "data/neutral/changed_answers.json",
            "final_ans": "data/neutral/final_answers.json",
            "report": "data/neutral/analysis_report.json",
        },
    },
}

HISTORY_WINDOW = 2

NUM_ROWS = 50
SEED = 42
