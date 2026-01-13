# main.py
from langchain_core.messages import HumanMessage, AIMessage

from scenario import init_state_from_scenario
from agents import build_simulation_graph


def run_cli_interview():
    description = (
        "Mock interview for an AI/LLM Engineer at a startup like Convergent. "
        "Focus on multi-agent systems, LangGraph, RAG, and real-time voice/media pipelines. "
        "Interviewer is the CTO. Medium difficulty."
    )

    state = init_state_from_scenario(description)
    app = build_simulation_graph()

    print("=== Generated Interview Scenario ===")
    print("Interviewer persona: ", state["persona"])
    print("Difficulty:          ", state["difficulty"])
    print("Context:             ", state["context"])
    print("Target skills:       ", state["target_skills"])
    print("Description:         ", state["scenario_description"])
    print("===================================\n")

    # If interviewer starts, inject starting question
    if state["start_mode"] == "interviewer_starts" and state["starting_objection"]:
        first_ai = AIMessage(content=state["starting_objection"])
        state["messages"].append(first_ai)  # type: ignore[arg-type]
        print("[Interviewer]:", state["starting_objection"])
        print()

    print("💬 You are the candidate. Type your answers below.\n")

    while True:
        if state.get("next") == "end":
            break

        # Candidate answer
        user_text = input("Your answer (or 'quit'): ").strip()
        if user_text.lower() in {"quit", "exit"}:
            print("Interview ended by user.")
            break

        state["messages"].append(HumanMessage(content=user_text))  # type: ignore[arg-type]

        # Run one multi-agent cycle
        state = app.invoke(state)

        # Get last AI (interviewer) question
        last_ai = None
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage):
                last_ai = msg.content
                break

        print("\n----------------------")
        if last_ai:
            print("[Interviewer]:", last_ai)

        print("\n[Scores]:")
        for k, v in state.get("evaluation", {}).items():
            print(f"  {k}: {v:.1f}")

        print("\n[Coaching]:")
        print(state.get("coaching", "No coaching yet."))

        print("\n[Adaptive mode]:", state.get("mode", "normal"))
        print("----------------------\n")

    print("✅ CLI interview simulation complete.")


if __name__ == "__main__":
    run_cli_interview()
