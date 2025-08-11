# CrewAI Smart Grocery Manager Agent

A sophisticated multi-agent system for intelligent grocery management using CrewAI framework.

## Overview

The Smart Grocery Manager Agent demonstrates advanced multi-agent orchestration using CrewAI to automate household grocery management. The system processes receipt data, estimates expiration dates, tracks inventory consumption, and provides personalized recipe recommendations.

## Capabilities

- **Receipt Processing**: Extracts item details, quantities, and units from markdown receipt files
- **Expiration Date Estimation**: Web-based research to determine shelf life and calculate expiration dates
- **Inventory Tracking**: Interactive consumption tracking with real-time inventory updates
- **Recipe Recommendations**: Intelligent recipe suggestions based on available ingredients
- **Multi-Agent Coordination**: Seamless workflow between specialized agents

## Technical Skills Demonstrated

### **Multi-Agent Systems**
- **CrewAI Framework**: Advanced agent orchestration and task management
- **Agent Specialization**: Domain-specific agents with distinct roles and personalities
- **Inter-Agent Communication**: Context sharing and dependency management
- **Human-in-the-Loop**: Interactive user input integration

### **Data Processing & Management**
- **File I/O Operations**: Receipt data loading and JSON output generation
- **Data Extraction**: Structured information parsing from unstructured text
- **Inventory Management**: Real-time stock tracking and consumption calculations
- **Date Calculations**: Expiration date estimation and time-based logic

### **Web Integration**
- **Web Search Tools**: Automated research using specialized search agents
- **API Integration**: External service integration for enhanced functionality
- **Content Retrieval**: Dynamic information gathering from web sources

### **Environment & Configuration**
- **Environment Variables**: Secure API key management with python-dotenv
- **Path Management**: Robust file path handling for cross-platform compatibility
- **Error Handling**: Comprehensive exception management and user feedback

## Tech Stack

- **Core Framework**: CrewAI for multi-agent orchestration
- **Web Tools**: crewai_tools.WebsiteSearchTool for web search capabilities
- **Environment Management**: python-dotenv for configuration
- **Data Formats**: JSON for structured data exchange
- **API Integration**: OpenAI for language model capabilities

## Required Files & Setup

### **Directory Structure**
```
ai_agents/CrewAI/
├── smart_grocery_manager_agent.py    # Main agent system
├── input/
│   └── grocery_receipt.md           # Receipt data in markdown format
├── output/
│   ├── grocery_tracker.json         # Inventory tracking results
│   └── recipe_recommendation.json   # Recipe suggestions
└── README.md                        # This file
```

### **Environment Variables**
Create a `.env` file in your project root:
```env
OPENAI_API_KEY=your_openai_api_key_here
LLAMA_OCR_API_KEY=your_llama_ocr_key_here  # Optional
```

### **Sample Receipt Format** (`input/grocery_receipt.md`)
```markdown
# Grocery Receipt

## Items Purchased
- Milk - 2 liters
- Bread - 1 loaf
- Apples - 1.5 kg
- Chicken Breast - 500g
- Rice - 2 kg

Purchase Date: 2024-11-16
```

## How to Run

### **Command Line Execution**
```bash
cd ai_agents/CrewAI
python smart_grocery_manager_agent.py
```

### **Programmatic Usage**
```python
from smart_grocery_manager_agent import run_grocery_management_workflow

# Run the complete workflow
result = run_grocery_management_workflow(
    receipt_file_path="input/grocery_receipt.md",
    purchase_date="2024-11-16"
)

print("Workflow completed:", result)
```

### **Individual Agent Creation**
```python
from smart_grocery_manager_agent import (
    create_receipt_interpreter_agent,
    create_expiration_date_agent,
    create_grocery_tracker_agent,
    create_recipe_recommendation_agent
)

# Create specific agents
receipt_agent = create_receipt_interpreter_agent()
expiration_agent = create_expiration_date_agent()
tracker_agent = create_grocery_tracker_agent()
recipe_agent = create_recipe_recommendation_agent()
```

## Architecture Patterns

### **Agent Specialization**
- **Receipt Interpreter**: Data extraction and parsing specialist
- **Expiration Specialist**: Web research and date calculation expert
- **Inventory Tracker**: Real-time consumption and stock management
- **Recipe Specialist**: Culinary optimization and ingredient matching

### **Workflow Orchestration**
1. **Receipt Processing** → Extract items and quantities
2. **Expiration Research** → Determine shelf life and dates
3. **Inventory Tracking** → User input and consumption updates
4. **Recipe Recommendations** → Optimize ingredient usage

### **Data Flow**
```
Receipt Data → Item Extraction → Expiration Dates → User Consumption → Recipe Suggestions
     ↓              ↓               ↓                  ↓                ↓
   Markdown    JSON Structure   Enhanced JSON    Updated Inventory   Final Recipes
```

## Use Cases

- **Household Management**: Automate grocery tracking and meal planning
- **Waste Reduction**: Optimize consumption based on expiration dates
- **Meal Planning**: Intelligent recipe suggestions using available ingredients
- **Inventory Control**: Real-time tracking of grocery consumption
- **Smart Shopping**: Data-driven restocking recommendations

## Dependencies

See `requirements.txt` for complete dependency list:
- `crewai`: Multi-agent framework
- `crewai-tools`: Web search and utility tools
- `python-dotenv`: Environment variable management
- `langchain-openai`: OpenAI integration
- Additional support libraries for robust functionality

This project showcases advanced AI agent coordination, real-world problem solving, and practical household automation using cutting-edge multi-agent technologies.
