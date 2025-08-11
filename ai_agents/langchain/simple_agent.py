"""
Simple conversational agent demonstrating how to persist chat history with LangChain.

Overview:
- Uses `langchain-openai` to access an OpenAI chat model.
- Stores per-session conversation state in `ChatMessageHistory` (from `langchain_community`).
- Wraps a prompt and model with `RunnableWithMessageHistory` so history is read/written automatically.
- Loads `OPENAI_API_KEY` from the environment (dotenv is supported).
- Runs a two-turn example conversation and prints the saved history at the end.

Usage:
1) Ensure `OPENAI_API_KEY` is set in your environment (or in a `.env` file).
2) Run this script: `python ai_agents/simple_agent.py`.
"""

from langchain_openai import ChatOpenAI
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import os
from dotenv import load_dotenv
os.environ["OPENAI_API_KEY"] = os.getenv('OPENAI_API_KEY')

load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", max_tokens=1000, temperature=0)

store = {}

def get_chat_history(session_id: str):
    """Return the `ChatMessageHistory` for the given session.

    Creates and stores a new history on first access. This function is passed
    to `RunnableWithMessageHistory` so the chain can retrieve and persist
    messages for the provided `session_id` automatically during each call.
    """
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_chat_history,
    input_messages_key="input",
    history_messages_key="history"
)

session_id = "user_123"


response1 = chain_with_history.invoke(
    {"input": "Hello! How are you?"},
    config={"configurable": {"session_id": session_id}}
)
print("AI:", response1.content)

response2 = chain_with_history.invoke(
    {"input": "What was my previous message?"},
    config={"configurable": {"session_id": session_id}}
)
print("AI:", response2.content)


print("\nConversation History:")
for message in store[session_id].messages:
    print(f"{message.type}: {message.content}")