"""
Data Analyst Agent: clean, importable module for analyzing a Pandas DataFrame with LangChain.

This module:
- Generates a reproducible sample dataset of car sales
- Creates a LangChain pandas DataFrame agent backed by an OpenAI chat model
- Exposes a small API to ask questions programmatically, returning the agent's reply

Notes:
- Set OPENAI_API_KEY in your environment (use a .env file or system env var). This module will load .env if present.
- The agent is configured with allow_dangerous_code=True so it can run Python to analyze the DataFrame. Use with care.
"""

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import os
import pandas as pd
from dotenv import load_dotenv
from langchain.agents import AgentType
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI


# Load environment variables from .env (if present). ChatOpenAI reads OPENAI_API_KEY from env.
load_dotenv()


def generate_sample_dataframe(num_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic synthetic dataset for demo/experimentation.

    Parameters:
        num_rows: Number of rows to generate
        seed: Random seed for reproducibility

    Returns:
        DataFrame sorted by date with car attributes and pricing fields
    """
    np.random.seed(seed)

    start_date = datetime(2022, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(num_rows)]

    makes = [
        "Toyota",
        "Honda",
        "Ford",
        "Chevrolet",
        "Nissan",
        "BMW",
        "Mercedes",
        "Audi",
        "Hyundai",
        "Kia",
    ]
    models = ["Sedan", "SUV", "Truck", "Hatchback", "Coupe", "Van"]
    colors = ["Red", "Blue", "Black", "White", "Silver", "Gray", "Green"]

    data = {
        "Date": dates,
        "Make": np.random.choice(makes, num_rows),
        "Model": np.random.choice(models, num_rows),
        "Color": np.random.choice(colors, num_rows),
        "Year": np.random.randint(2015, 2023, num_rows),
        "Price": np.random.uniform(20000, 80000, num_rows).round(2),
        "Mileage": np.random.uniform(0, 100000, num_rows).round(0),
        "EngineSize": np.random.choice([1.6, 2.0, 2.5, 3.0, 3.5, 4.0], num_rows),
        "FuelEfficiency": np.random.uniform(20, 40, num_rows).round(1),
        "SalesPerson": np.random.choice(["Alice", "Bob", "Charlie", "David", "Eva"], num_rows),
    }

    return pd.DataFrame(data).sort_values("Date")


def create_data_agent(
    dataframe: pd.DataFrame,
    *,
    model_name: str = "gpt-4o",
    temperature: float = 0.0,
    verbose: bool = False,
) -> Any:
    """Create a LangChain pandas DataFrame agent for the provided DataFrame.

    The agent may execute Python code to analyze the dataframe (allow_dangerous_code=True).
    Returns a runnable agent that supports `invoke` with {"input": question}.
    """
    llm = ChatOpenAI(model=model_name, temperature=temperature)
    agent = create_pandas_dataframe_agent(
        llm,
        dataframe,
        verbose=verbose,
        allow_dangerous_code=True,  # Enables Python execution for data analysis
        agent_type=AgentType.OPENAI_FUNCTIONS,
    )
    return agent


def ask_agent(agent: Any, question: str) -> str:
    """Ask a natural-language question of the agent and return its answer as text.

    This uses the Runnable interface (`invoke`) which is stable across newer LangChain versions.
    """
    result = agent.invoke({"input": question})
    if isinstance(result, dict) and "output" in result:
        return str(result["output"])
    return str(result)


if __name__ == "__main__":
    # Example usage: kept minimal and quiet by default
    df = generate_sample_dataframe()
    agent = create_data_agent(df, verbose=False)

    example_questions = [
        "What are the column names in this dataset?",
        "How many rows are in this dataset?",
        "What is the average price of cars sold?",
    ]

    for q in example_questions:
        answer = ask_agent(agent, q)
        print(f"Q: {q}\nA: {answer}\n")