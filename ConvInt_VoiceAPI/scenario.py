# scenario.py
from typing import List, Dict, Optional, TypedDict
import json
import re

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from config import OPENAI_API_KEY

MODEL_NAME = "gpt-4o-mini"  # you can change to gpt-4.1 if you have access


class SimulationState(TypedDict):
    messages: List  # list[BaseMessage], but we avoid circular import here
    persona: str    # "founder" | "hiring_manager" | "cto"
    turn: int       # candidate turns so far
    evaluation: Dict[str, float]
    coaching: str
    next: str       # "dialogue" | "evaluator" | "coach" | "safety" | "end"
    mode: str       # "support" | "normal" | "advanced"

    # Scenario-related fields
    difficulty: str
    context: str
    start_mode: str
    starting_objection: Optional[str]
    target_skills: List[str]
    scenario_description: str


def persona_description(persona: str) -> str:
    if persona == "founder":
        return (
            "You are the founder of an early-stage AI startup. "
            "You care about speed, ownership, and whether the candidate can ship things end-to-end."
        )
    elif persona == "hiring_manager":
        return (
            "You are the hiring manager for an AI/LLM Engineer role. "
            "You care about technical depth, collaboration, and ability to learn fast."
        )
    elif persona == "cto":
        return (
            "You are the CTO of an AI company. "
            "You care about architecture decisions, scalability, risk, and long-term technical vision."
        )
    else:
        return "You are a generic interviewer evaluating an AI/LLM Engineer."


def generate_scenario_config(user_description: str) -> Dict:
    """
    Use LLM to turn a natural language scenario description into
    a structured JSON scenario config for an interview.
    """
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.5, api_key=OPENAI_API_KEY)

    prompt = f"""
You are a scenario generation agent for a mock job interview simulation
for an AI / LLM Engineer role at an AI startup.

User description of the scenario:
\"\"\"{user_description}\"\"\"

Your job is to generate a JSON config with the following fields:

- persona: one of ["founder", "hiring_manager", "cto"]
- difficulty: one of ["easy", "medium", "hard"]
- start_mode: one of ["interviewer_starts", "candidate_starts"]
- context: a short 1–2 sentence description of the interview context
- starting_objection: a short opening interview question the interviewer might ask
  (if start_mode is "interviewer_starts"; otherwise can be null or empty)
- target_skills: 3–5 skills chosen from:
  ["clarity", "technical_depth", "structure", "relevance", "confidence", "experience", "learning_mindset"]
- scenario_description: 2–3 sentences describing the scenario in natural language.

Return STRICT JSON in this format (no explanation, no markdown):

{{
  "persona": "...",
  "difficulty": "...",
  "start_mode": "...",
  "context": "...",
  "starting_objection": "...",
  "target_skills": ["...", "..."],
  "scenario_description": "..."
}}
"""

    response = llm.invoke([HumanMessage(content=prompt)]).content

    try:
        config = json.loads(response)
    except Exception:
        m = re.search(r"\{.*\}", response, re.DOTALL)
        if not m:
            raise ValueError("Could not parse scenario config JSON.")
        config = json.loads(m.group(0))

    persona = config.get("persona", "hiring_manager")
    if persona not in ["founder", "hiring_manager", "cto"]:
        persona = "hiring_manager"

    difficulty = config.get("difficulty", "medium")
    if difficulty not in ["easy", "medium", "hard"]:
        difficulty = "medium"

    start_mode = config.get("start_mode", "interviewer_starts")
    if start_mode not in ["interviewer_starts", "candidate_starts"]:
        start_mode = "interviewer_starts"

    context = config.get("context", "")
    starting_objection = config.get("starting_objection") or ""
    target_skills = config.get("target_skills", ["clarity", "technical_depth"])
    scenario_description = config.get("scenario_description", user_description)

    return {
        "persona": persona,
        "difficulty": difficulty,
        "start_mode": start_mode,
        "context": context,
        "starting_objection": starting_objection,
        "target_skills": target_skills,
        "scenario_description": scenario_description,
    }


def init_state_from_scenario(user_description: str) -> SimulationState:
    """
    Generate scenario config and build initial simulation state.
    """
    from langchain_core.messages import BaseMessage  # avoid circular import

    config = generate_scenario_config(user_description)

    state: SimulationState = {
        "messages": [],  # type: ignore[list-item]
        "persona": config["persona"],
        "turn": 0,
        "evaluation": {},
        "coaching": "",
        "next": "dialogue",
        "mode": "normal",
        "difficulty": config["difficulty"],
        "context": config["context"],
        "start_mode": config["start_mode"],
        "starting_objection": config["starting_objection"],
        "target_skills": config["target_skills"],
        "scenario_description": config["scenario_description"],
    }

    return state
