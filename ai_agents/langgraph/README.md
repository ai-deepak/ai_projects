# LangGraph Agents

This folder contains two sophisticated agents built with LangGraph and LangChain, demonstrating advanced workflow orchestration and multi-agent systems.

## Agents Overview

### 1. **Generative AI Career Coach Agent** (`genAI_career_coach_agent.py`)
A comprehensive career development assistant that routes user queries across multiple specialized capabilities using a sophisticated LangGraph workflow.

**Capabilities:**
- **Learning Resources**: Tutorial creation and Q&A sessions for Generative AI topics
- **Resume Building**: Interactive resume creation with AI guidance
- **Interview Preparation**: Mock interviews and curated question banks
- **Job Search**: Web search integration for job market analysis

**Technical Skills Demonstrated:**
- **LangGraph State Management**: Complex `StateGraph` with conditional routing and multiple workflow paths
- **Multi-Agent Architecture**: Specialized agent classes for different career domains
- **Dynamic Workflow Routing**: Conditional edges based on LLM categorization
- **Tool Integration**: DuckDuckGo web search integration via `langchain_community.tools.ddg_search.tool`
- **Memory Management**: Conversation history trimming and state persistence
- **File I/O**: Automated markdown file generation with timestamps

### 2. **Itinerary Planning Agent** (`iternary_planning_agent.py`)
A streamlined travel planning workflow that demonstrates clean, minimal LangGraph implementation.

**Capabilities:**
- Interactive city and interest collection
- AI-generated day-trip itineraries
- Stateful conversation management

**Technical Skills Demonstrated:**
- **Simple StateGraph Design**: Clean, linear workflow with minimal complexity
- **User Input Handling**: Interactive prompts with state validation
- **Prompt Engineering**: Structured ChatPromptTemplate usage
- **State Management**: TypedDict state with proper annotations

## Tech Stack & Libraries

### Core Frameworks
- **LangGraph**: Advanced workflow orchestration and state management
- **LangChain**: LLM integration, prompt management, and agent frameworks
- **LangChain OpenAI**: GPT-4o-mini integration for natural language processing

### Key Libraries & Tools
- **`langchain_openai.ChatOpenAI`**: OpenAI model integration with temperature control
- **`langchain_core.prompts.ChatPromptTemplate`**: Structured prompt management
- **`langchain_core.messages`**: Message types (HumanMessage, AIMessage, SystemMessage)
- **`langchain_community.tools.ddg_search.tool.DuckDuckGoSearchResults`**: Web search capabilities
- **`langchain.agents.create_tool_calling_agent`**: Agent creation with tool access
- **`langchain.agents.AgentExecutor`**: Agent execution and error handling

### Development Tools
- **`python-dotenv`**: Environment variable management
- **`typing`**: Type hints and TypedDict for state management
- **`datetime`**: Timestamp generation for file management

## Skills Highlighted

### Advanced LangGraph Concepts
- **StateGraph Composition**: Building complex, multi-path workflows
- **Conditional Routing**: Dynamic path selection based on LLM decisions
- **Node Management**: Adding, connecting, and managing workflow nodes
- **Edge Configuration**: Conditional edges with routing functions

### LangChain Integration
- **Agent Creation**: Building specialized agents for different domains
- **Tool Integration**: Web search and external API integration
- **Prompt Engineering**: Structured prompts with variable substitution
- **Memory Management**: Conversation history and state persistence

### Software Architecture
- **Modular Design**: Separate agent classes for different functionalities
- **State Management**: TypedDict-based state with proper validation
- **Error Handling**: Graceful error handling and user feedback
- **File Management**: Automated file generation and organization

## Setup & Usage

### Prerequisites
```bash
pip install -r requirements.txt
```

### Environment Variables
Set your OpenAI API key:
```bash
export OPENAI_API_KEY="your_key_here"
# or create a .env file
```

### Running the Agents

**Career Coach Agent:**
```bash
python ai_agents/langgraph/genAI_career_coach_agent.py
```

**Itinerary Planner:**
```bash
python ai_agents/langgraph/iternary_planning_agent.py
```

### Programmatic Usage
```python
from ai_agents.langgraph.genAI_career_coach_agent import run_user_query
from ai_agents.langgraph.iternary_planning_agent import run_travel_planner

# Career coaching
result = run_user_query("Help me prepare for an AI interview")

# Travel planning
itinerary = run_travel_planner("I want to visit Paris", verbose=True)
```

## Architecture Patterns

### StateGraph Workflow Design
Both agents demonstrate different approaches to LangGraph workflow design:
- **Career Coach**: Complex, multi-branch workflow with conditional routing
- **Itinerary Planner**: Simple, linear workflow with clear state transitions

### Agent Class Design
- **LearningResourceAgent**: Tutorial creation and Q&A sessions
- **InterviewAgent**: Interview preparation and mock interviews
- **ResumeMaker**: Resume creation with AI guidance
- **JobSearch**: Job market analysis and search

### State Management
- **TypedDict**: Type-safe state definitions
- **State Validation**: Input validation and state checking
- **Memory Management**: Conversation history trimming and persistence

## Use Cases

### Career Development
- Learning path guidance for AI/ML professionals
- Interview preparation and practice
- Resume optimization and creation
- Job market research and analysis

### Travel Planning
- Interactive itinerary generation
- User preference collection
- AI-powered travel recommendations
- Stateful conversation management

## Notes

- The Career Coach Agent uses web search tools that may generate deprecation warnings (already addressed with `ddgs` package)
- Both agents are designed to be importable and reusable in larger applications
- File outputs are automatically saved to an `Agent_output/` directory with timestamps
- The agents demonstrate both simple and complex LangGraph patterns for different use cases
