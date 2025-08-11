"""
Itinerary Planning Agent using LangGraph and LangChain.

Builds a simple multi-step workflow that:
- Collects a city and user interests via prompts
- Calls an OpenAI chat model to generate a concise day-trip itinerary

Skills/stack used:
- LangGraph `StateGraph` to compose a small stateful workflow
- LangChain `ChatOpenAI` and `ChatPromptTemplate` for prompting
- Clean structure with minimal printing and clear docstrings

Usage:
- Ensure `OPENAI_API_KEY` is set in your environment (or in a `.env` file)
- Run the module directly for a minimal interactive flow
"""

from typing import TypedDict, Annotated, List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

load_dotenv()

class PlannerState(TypedDict):
    messages: Annotated[List[HumanMessage | AIMessage], "The messages in the conversation"]
    city: str
    interests: List[str]
    itinerary: str

llm = ChatOpenAI(model="gpt-4o-mini")


itinerary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful travel assistant. Create a day trip itinerary for {city} based on the user's interests: {interests}. Provide a brief, bulleted itinerary."),
    ("human", "Create an itinerary for my day trip."),
])

def input_city(state: PlannerState) -> PlannerState:
    """Collect the trip city from the user if not already provided."""
    if state.get("city"):
        return state
    user_message = input("Enter the city for your day trip: ")
    return {
        **state,
        "city": user_message,
        "messages": state["messages"] + [HumanMessage(content=user_message)],
    }

def input_interests(state: PlannerState) -> PlannerState:
    """Collect user interests (comma-separated) if not already provided."""
    if state.get("interests"):
        return state
    user_message = input(
        f"Enter your interests for the trip to {state['city']} (comma-separated): "
    )
    return {
        **state,
        "interests": [interest.strip() for interest in user_message.split(",")],
        "messages": state["messages"] + [HumanMessage(content=user_message)],
    }

def create_itinerary(state: PlannerState) -> PlannerState:
    """Call the LLM to generate the itinerary and store it in state."""
    response = llm.invoke(
        itinerary_prompt.format_messages(
            city=state["city"], interests=", ".join(state["interests"])
        )
    )
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=response.content)],
        "itinerary": response.content,
    }

workflow = StateGraph(PlannerState)

workflow.add_node("input_city", input_city)
workflow.add_node("input_interests", input_interests)
workflow.add_node("create_itinerary", create_itinerary)

workflow.set_entry_point("input_city")

workflow.add_edge("input_city", "input_interests")
workflow.add_edge("input_interests", "create_itinerary")
workflow.add_edge("create_itinerary", END)

app = workflow.compile()


def run_travel_planner(user_request: str, *, verbose: bool = False) -> str:
    """Run the planner once and return the final itinerary text.

    Parameters:
        user_request: Initial natural-language request to seed the conversation
        verbose: When True, prints the final itinerary

    Returns:
        Generated itinerary as a string
    """
    state = {
        "messages": [HumanMessage(content=user_request)],
        "city": "",
        "interests": [],
        "itinerary": "",
    }
    final_state = app.invoke(state)
    itinerary = final_state.get("itinerary", "")
    if verbose and itinerary:
        print(itinerary)
    return itinerary


if __name__ == "__main__":
    # Minimal interactive run; prints only the final itinerary when complete.
    run_travel_planner("I want to plan a day trip.", verbose=True)