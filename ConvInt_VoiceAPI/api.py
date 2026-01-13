# api.py
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any
import uuid
import tempfile

from config import openai_client
from scenario import init_state_from_scenario
from agents import simulation_app

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import END

app = FastAPI(title="Convergent-style Interview Simulation API")

# ---- CORS (so a local HTML page can call the API) ----
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # dev-only, this is okay for your laptop
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- In-memory session store ----
SESSIONS: Dict[str, Dict[str, Any]] = {}


# ---------- Pydantic models ----------

class StartRequest(BaseModel):
    description: str


class StartResponse(BaseModel):
    session_id: str
    persona: str
    difficulty: str
    context: str
    target_skills: list[str]
    mode: str
    opening_question: str | None = None


class AnswerRequest(BaseModel):
    session_id: str
    answer: str


class AnswerResponse(BaseModel):
    session_id: str
    question: str | None
    scores: Dict[str, float]
    coaching: str
    mode: str
    done: bool
    transcript: str | None = None   # for audio endpoint reuse


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- Text-based endpoints (already working) ----------

@app.post("/interview/start", response_model=StartResponse)
def start_interview(req: StartRequest):
    state = init_state_from_scenario(req.description)

    # Orchestrator decides first step but we don't run the graph yet for text mode.
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = state

    opening_question = state.get("starting_objection") or None

    return StartResponse(
        session_id=session_id,
        persona=state["persona"],
        difficulty=state["difficulty"],
        context=state["context"],
        target_skills=state["target_skills"],
        mode=state.get("mode", "normal"),
        opening_question=opening_question,
    )


@app.post("/interview/answer", response_model=AnswerResponse)
def answer_interview(req: AnswerRequest):
    if req.session_id not in SESSIONS:
        raise ValueError("Unknown session_id")

    state = SESSIONS[req.session_id]

    # Append candidate answer
    state["messages"].append(HumanMessage(content=req.answer))

    # Run one full multi-agent cycle
    state = simulation_app.invoke(state)

    # Save back
    SESSIONS[req.session_id] = state

    # Get last AI question
    last_ai = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage):
            last_ai = msg.content
            break

    done = state.get("next") == "end"

    return AnswerResponse(
        session_id=req.session_id,
        question=last_ai,
        scores=state.get("evaluation", {}),
        coaching=state.get("coaching", ""),
        mode=state.get("mode", "normal"),
        done=done,
        transcript=None,
    )


# ---------- NEW: audio-based endpoint ----------

@app.post("/interview/answer-audio", response_model=AnswerResponse)
async def answer_interview_audio(
    session_id: str = Form(...),
    audio: UploadFile = File(...)
):
    """
    Accepts an audio recording from the browser, transcribes it with Whisper,
    feeds it into the same multi-agent interview pipeline, and returns the next question + scores.
    """
    if session_id not in SESSIONS:
        raise ValueError("Unknown session_id")

    state = SESSIONS[session_id]

    # Save uploaded audio to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=audio.filename) as tmp:
        content = await audio.read()
        tmp.write(content)
        tmp_path = tmp.name

    # Transcribe with Whisper
    with open(tmp_path, "rb") as f:
        transcript_obj = openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
        )
    transcript = transcript_obj.text.strip()

    # Append candidate answer as text
    state["messages"].append(HumanMessage(content=transcript))

    # Run one full multi-agent cycle
    state = simulation_app.invoke(state)
    SESSIONS[session_id] = state

    # Get last AI question
    last_ai = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage):
            last_ai = msg.content
            break

    done = state.get("next") == "end"

    return AnswerResponse(
        session_id=session_id,
        question=last_ai,
        scores=state.get("evaluation", {}),
        coaching=state.get("coaching", ""),
        mode=state.get("mode", "normal"),
        done=done,
        transcript=transcript,  # so you can see what Whisper heard
    )

