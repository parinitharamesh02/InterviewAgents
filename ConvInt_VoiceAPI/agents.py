# agents.py
from typing import Dict
import json
import re

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from config import OPENAI_API_KEY
from scenario import SimulationState, persona_description

MODEL_NAME = "gpt-4o-mini"


# Optional tiny "RAG" context to make interviewer questions realistic.
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

_docs = [
    Document(
        page_content="""
You are interviewing a candidate for an AI / LLM Engineer role at a company building
multi-agent, real-time training simulations.

Core focus areas:
- Multi-agent architectures using frameworks like LangGraph / LangChain / AutoGen.
- RAG systems grounded in company-specific documentation.
- Real-time media and voice pipelines (Whisper, TTS, WebRTC, Realtime APIs).
- Production-quality engineering (testing, observability, scalability).
- Human-centric design: enhancing humans, not replacing them.
""",
        metadata={"source": "role_context"},
    ),
]

_embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
_vectorstore = FAISS.from_documents(_docs, embedding=_embeddings)
_retriever = _vectorstore.as_retriever(search_kwargs={"k": 2})


MAX_TURNS = 3  # candidate turns per interview


def orchestrator_node(state: SimulationState) -> SimulationState:
    turn = state.get("turn", 0)
    if turn >= MAX_TURNS:
        return {**state, "next": "end"}
    else:
        return {**state, "next": "dialogue"}


def dialogue_node(state: SimulationState) -> SimulationState:
    """Interviewer agent: asks questions based on persona + context + candidate's last answer + adaptive mode."""
    messages = state["messages"]
    persona = state["persona"]
    context_text = state.get("context", "")
    mode = state.get("mode", "normal")

    # Last human message = candidate's last response
    last_candidate_answer = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_candidate_answer = msg.content
            break

    query = last_candidate_answer or "Ask a good opening interview question for an AI/LLM Engineer."

    docs = _retriever.invoke(query)
    kb_context = "\n\n".join([d.page_content for d in docs])

    if mode == "support":
        mode_instructions = """
You are in SUPPORT mode:
- Ask simpler, more guided questions.
- Break big concepts into smaller pieces.
- Help the candidate succeed by framing the question clearly.
- Avoid extremely deep or confrontational questions.
"""
    elif mode == "advanced":
        mode_instructions = """
You are in ADVANCED mode:
- The candidate is performing very well.
- Ask deep, architecture-level questions.
- Probe tradeoffs, failure modes, scaling, latency, observability.
- You can reference multi-agent orchestration, LangGraph graphs, state management, streaming pipelines, etc.
- Keep questions challenging but still fair.
"""
    else:
        mode_instructions = """
You are in NORMAL mode:
- Ask realistic interview questions with a mix of technical and behavioral focus.
- Moderate difficulty.
"""

    system_prompt = f"""
You are an INTERVIEWER in a mock job interview for an AI / LLM Engineer role
at a company that builds multi-agent, real-time training simulations.

Persona:
{persona_description(persona)}

Interview context:
{context_text}

Current adaptive mode: {mode}

{mode_instructions}

Your job:
- Ask ONE clear, focused question at a time.
- Vary between:
  - system design (multi-agent, LangGraph, RAG)
  - applied (voice pipelines, Whisper, Realtime APIs)
  - behavioral (ownership, learning, ambiguity).
- Base follow-up questions on the candidate's previous answer when available.
- Keep your tone professional, direct, and human.
- Do NOT answer your own questions. Your output should be just the next question.

You may reference the following context if helpful, but keep questions interview-style:

Interview context docs:
{kb_context}
"""

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.7, api_key=OPENAI_API_KEY)
    convo = [SystemMessage(content=system_prompt)] + messages  # type: ignore[list-item]
    interviewer_question = llm.invoke(convo)

    new_messages: list[BaseMessage] = messages + [interviewer_question]  # type: ignore[assignment]
    return {
        **state,
        "messages": new_messages,
        "turn": state.get("turn", 0) + 1,
        "next": "evaluator",
    }


def evaluator_node(state: SimulationState) -> SimulationState:
    """Evaluate the candidate's last answer as an interview response."""
    messages = state["messages"]
    difficulty = state.get("difficulty", "medium")
    target_skills = state.get("target_skills", [])

    # Last HumanMessage (candidate)
    last_human_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_idx = i
            break

    if last_human_idx is None:
        return {**state, "next": "coach"}

    last_candidate_msg = messages[last_human_idx].content

    # Last AIMessage before that human (interviewer question)
    last_interviewer_msg = None
    for j in range(last_human_idx - 1, -1, -1):
        if isinstance(messages[j], AIMessage):
            last_interviewer_msg = messages[j].content
            break

    if last_interviewer_msg is None:
        last_interviewer_msg = "General interview question about AI/LLM engineering."

    eval_prompt = f"""
You are an evaluation agent for a mock job interview for an AI / LLM Engineer.

Scenario difficulty: {difficulty}
Target skills for this scenario: {target_skills}

Score the candidate's last response against this rubric (0–10 each):
- clarity (how clear and structured the answer was)
- technical_depth (quality of technical reasoning, not buzzwords)
- structure (how well the answer is organized / step-by-step)
- relevance (does it answer the actual question)
- confidence (tone, ownership, decisiveness)
- learning_mindset (willingness to learn, acknowledge unknowns realistically)

IMPORTANT:
- If the candidate explicitly says they don't know, is confused, or does not attempt an answer,
  you should give LOW scores (0–3) for technical_depth, clarity, structure, and confidence.
- Only give scores above 7 when the answer is well-structured, technically solid, and clearly addresses the question.

Interviewer asked:
\"\"\"{last_interviewer_msg}\"\"\"

Candidate responded:
\"\"\"{last_candidate_msg}\"\"\"

Return STRICT JSON of the form:
{{
  "clarity": float,
  "technical_depth": float,
  "structure": float,
  "relevance": float,
  "confidence": float,
  "learning_mindset": float
}}
No explanation, just JSON.
"""

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.0, api_key=OPENAI_API_KEY)
    response = llm.invoke([HumanMessage(content=eval_prompt)])
    text = response.content

    scores: Dict[str, float] = {}
    try:
        scores = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                scores = json.loads(match.group(0))
            except Exception:
                pass

    default_scores = {
        "clarity": 5.0,
        "technical_depth": 5.0,
        "structure": 5.0,
        "relevance": 5.0,
        "confidence": 5.0,
        "learning_mindset": 5.0,
    }
    default_scores.update({k: float(v) for k, v in scores.items() if k in default_scores})

    return {
        **state,
        "evaluation": default_scores,
        "next": "coach",
    }


def coach_node(state: SimulationState) -> SimulationState:
    """Generate coaching feedback AND set adaptive mode."""
    scores = state.get("evaluation", {})
    messages = state["messages"]
    target_skills = state.get("target_skills", [])

    last_candidate_msg = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_candidate_msg = msg.content
            break

    avg_score = 5.0
    if scores:
        avg_score = sum(scores.values()) / len(scores.values())

    if avg_score < 4.0:
        new_mode = "support"
    elif avg_score > 7.5:
        new_mode = "advanced"
    else:
        new_mode = "normal"

    coaching_prompt = f"""
You are a coaching agent in a mock job interview simulation for an AI / LLM Engineer.

Current average score: {avg_score:.2f}
New adaptive mode to apply: {new_mode}
Scores:
{json.dumps(scores, indent=2)}

Target skills for this scenario: {target_skills}

Candidate's last response:
\"\"\"{last_candidate_msg}\"\"\"

Give:
1. One short positive reinforcement sentence.
2. 2-3 specific, actionable coaching tips, focusing on weaker scores and target skills.
3. Mention briefly how the candidate can move towards or maintain a higher mode (e.g., from support -> normal -> advanced).
4. Keep it under 6 bullet points.

Respond in plain text.
"""

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.7, api_key=OPENAI_API_KEY)
    response = llm.invoke([HumanMessage(content=coaching_prompt)])

    return {
        **state,
        "coaching": response.content,
        "mode": new_mode,
        "next": "safety",
    }


def safety_node(state: SimulationState) -> SimulationState:
    """Simple safety/compliance checker."""
    messages = state["messages"]

    last_candidate_msg = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_candidate_msg = msg.content
            break

    safety_prompt = f"""
You are a safety agent for a mock interview system.

Review the candidate's last message for:
- discriminatory language
- abusive or harassing content
- extremely inappropriate content

If it's all fine, respond with: "SAFE".
If not, respond with: "UNSAFE: <one sentence explanation>".
"""

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.0, api_key=OPENAI_API_KEY)
    response = llm.invoke([HumanMessage(content=safety_prompt)])

    safety_flag = response.content.strip()

    coaching = state.get("coaching", "")
    coaching += f"\n\n[Safety check]: {safety_flag}"

    return {
        **state,
        "coaching": coaching,
        "next": "orchestrator",
    }


def build_simulation_graph():
    workflow = StateGraph(SimulationState)

    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("dialogue", dialogue_node)
    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("coach", coach_node)
    workflow.add_node("safety", safety_node)
    # output node is implicit via END

    def route_from_orchestrator(state: SimulationState) -> str:
        return state["next"]

    workflow.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {"dialogue": "dialogue", "end": END},
    )

    workflow.add_edge("dialogue", "evaluator")
    workflow.add_edge("evaluator", "coach")
    workflow.add_edge("coach", "safety")
    workflow.add_edge("safety", "orchestrator")

    workflow.set_entry_point("orchestrator")

    app = workflow.compile()
    return app

# Build a single global simulation app instance
simulation_app = build_simulation_graph()
