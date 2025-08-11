## LangChain Agents (Simple Chat + Data Analyst)

This folder contains two illustrative agents built with LangChain and OpenAI:

- **`simple_agent.py`**: A minimal conversational agent that persists chat history per session using `ChatMessageHistory` and `RunnableWithMessageHistory`.
- **`data_analyst_agent.py`**: A Pandas DataFrame agent that can analyze a synthetic dataset by executing Python code via LangChain tools.

### Tech stack and skills demonstrated
- **LangChain (v0.2+ style)**: `RunnableWithMessageHistory`, prompt composition with `ChatPromptTemplate` and `MessagesPlaceholder`.
- **Memory**: `ChatMessageHistory` from `langchain_community`.
- **OpenAI chat models**: via `langchain-openai` (`ChatOpenAI`).
- **Pandas / NumPy**: Data generation and analysis dataset handling.
- **LangChain Pandas Agent**: `create_pandas_dataframe_agent` with `AgentType.OPENAI_FUNCTIONS`.
- **Environment management**: `.env` loading via `python-dotenv`.

### Setup
- Install dependencies from the workspace `requirements.txt`:

```
pip install -r requirements.txt
```

- Provide your OpenAI API key (either as an environment variable or in a `.env` file at the repo root):

```
OPENAI_API_KEY=your_key_here
```

### Files
- `ai_agents/langchain/simple_agent.py`
- `ai_agents/langchain/data_analyst_agent.py`

### How to run
- Simple chat agent:

```
python ai_agents/langchain/simple_agent.py
```

- Data analyst agent (prints concise Q/A for a few example questions):

```
python ai_agents/langchain/data_analyst_agent.py
```

### How to use programmatically
- Import and reuse the utilities in your own code.

```
from ai_agents.langchain.data_analyst_agent import (
    generate_sample_dataframe,
    create_data_agent,
    ask_agent,
)

# Build a dataframe and agent, then ask a question
df = generate_sample_dataframe(num_rows=1000)
agent = create_data_agent(df, model_name="gpt-4o", temperature=0)
answer = ask_agent(agent, "What are the column names?")
print(answer)
```

### Notes
- The data analyst agent enables Python execution (`allow_dangerous_code=True`) to analyze the dataframe. Use with care.
- The simple chat agent demonstrates per-session memory using `ChatMessageHistory` and the `configurable` `session_id`.

