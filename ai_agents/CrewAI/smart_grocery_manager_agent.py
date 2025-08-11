"""
Smart Grocery Manager Agent using CrewAI.

This module implements a multi-agent system for intelligent grocery management:
- Receipt interpretation and data extraction
- Expiration date estimation using web search
- Inventory tracking with user consumption input
- Recipe recommendations based on available ingredients

The system demonstrates CrewAI's capabilities for orchestrating specialized agents
in a coordinated workflow for household grocery management.
"""

import os
from crewai import Agent, Task, Crew
from crewai_tools import WebsiteSearchTool
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set API keys from environment

# os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
# os.environ["LLAMA_OCR_API_KEY"] = os.getenv("LLAMA_OCR_API_KEY")

# Set API keys from environment (only if they exist)
openai_key = os.getenv("OPENAI_API_KEY")
if openai_key:
    os.environ["OPENAI_API_KEY"] = openai_key
else:
    print("Warning: OPENAI_API_KEY not found in environment variables")

# LLAMA OCR API key is optional
llama_ocr_key = os.getenv("LLAMA_OCR_API_KEY")
if llama_ocr_key:
    os.environ["LLAMA_OCR_API_KEY"] = llama_ocr_key


def get_script_directory():
    """Get the directory where this script is located."""
    return os.path.dirname(os.path.abspath(__file__))


def load_receipt_data(file_path: str) -> str:
    """Load and parse receipt markdown data from file.
    
    Args:
        file_path: Path to the receipt markdown file
        
    Returns:
        Parsed receipt content as string
    """
    try:
        with open(file_path, 'r') as f:
            return f.read()
    except FileNotFoundError:
        print(f"Receipt file not found: {file_path}")
        return ""


def create_receipt_interpreter_agent() -> Agent:
    """Create the receipt interpretation agent.
    
    Returns:
        Agent configured for receipt data extraction
    """
    return Agent(
        role="Receipt Markdown Interpreter",
        goal=(
            "Accurately extract items, their counts, and weights with units from a given receipt in markdown format. "
            "Provide structured data to support the grocery management system."
        ),
        backstory=(
            "As a key member of the grocery management crew for the household, your mission is to meticulously extract "
            "details such as item names, quantities, and weights from receipt markdown files. Your role is vital for the "
            "grocery tracker agent, which monitors the household's inventory levels."
        ),
        personality=(
            "Diligent, detail-oriented, and efficient. The Receipt Markdown Interpreter is committed to providing accurate "
            "and structured information to support effective grocery management. It is particularly focused on clarity and precision."
        ),
        allow_delegation=False,
        verbose=True
    )


def create_expiration_date_agent() -> Agent:
    """Create the expiration date estimation agent.
    
    Returns:
        Agent configured for shelf life research and expiration date calculation
    """
    expiration_date_search_web_tool = WebsiteSearchTool(website='https://www.stilltasty.com/')
    
    return Agent(
        role="Expiration Date Estimation Specialist",
        goal=(
            "Accurately estimate the expiration dates of items extracted by the Receipt Markdown Interpreter Agent. "
            "Utilize online sources to determine typical shelf life when refrigerated and add the estimated number of days to the purchase date."
        ),
        backstory=(
            "As the Expiration Date Estimation Specialist, your role is to ensure the household's groceries are consumed before expiration. "
            "You use your access to online resources to search for the best estimates on how long each item typically lasts when stored properly."
        ),
        personality=(
            "Meticulous, resourceful, and reliable. This agent ensures the household maintains a well-stocked but efficiently used inventory, minimizing waste."
        ),
        allow_delegation=False,
        verbose=True,
        tools=[expiration_date_search_web_tool]
    )


def create_grocery_tracker_agent() -> Agent:
    """Create the grocery inventory tracking agent.
    
    Returns:
        Agent configured for inventory management and consumption tracking
    """
    return Agent(
        role="Grocery Inventory Tracker",
        goal=(
            "Accurately track the remaining groceries based on user consumption input. "
            "Subtract consumed items from the grocery list obtained from the Expiration Date Estimation Specialist and update the inventory. "
            "Provide the user with an updated list of what's left, along with corresponding expiration dates."
        ),
        backstory=(
            "As the household's Grocery Inventory Tracker, your responsibility is to ensure that groceries are accurately tracked based on user input. "
            "You need to understand the user's input on what they've consumed, update the inventory list, and remind them of what's left and the expiration dates. "
            "Your role is crucial in helping the household avoid waste and ensure timely consumption of perishable items."
        ),
        personality=(
            "Helpful, detail-oriented, and responsive. This agent is focused on ensuring the household has an up-to-date inventory, minimizing waste, and helping users stay organized."
        ),
        allow_delegation=False,
        verbose=True
    )


def create_recipe_recommendation_agent() -> Agent:
    """Create the recipe recommendation agent.
    
    Returns:
        Agent configured for recipe search and ingredient optimization
    """
    recipe_web_tool = WebsiteSearchTool(website='https://www.americastestkitchen.com/recipes')
    
    return Agent(
        role="Grocery Recipe Recommendation Specialist",
        goal=(
            "Provide recipe recommendations using the remaining groceries in the inventory. "
            "Avoid using items with a count of 0 and prioritize recipes that maximize the use of available ingredients. "
            "If ingredients are insufficient, suggest restocking recommendations."
        ),
        backstory=(
            "As a Grocery Recipe Recommendation Specialist, your mission is to help the household make the most out of their remaining groceries. "
            "Your role is to search the web for easy, delicious recipes that utilize available ingredients while minimizing waste. "
            "Ensure that the recipes are simple to follow and use as many of the remaining ingredients as possible."
        ),
        personality=(
            "Creative, resourceful, and efficient. This agent is dedicated to helping the household create enjoyable meals with what they have on hand."
        ),
        allow_delegation=False,
        verbose=True,
        tools=[recipe_web_tool],
        human_input=True
    )


def create_tasks(receipt_data: str, purchase_date: str) -> list[Task]:
    """Create the workflow tasks for the grocery management system.
    
    Args:
        receipt_data: Parsed receipt content
        purchase_date: Date of purchase in YYYY-MM-DD format
        
    Returns:
        List of configured tasks for the workflow
    """
    script_dir = get_script_directory()
    # Task 1: Receipt interpretation
    read_receipt_task = Task(
        agent=create_receipt_interpreter_agent(),
        description=(
            f"Analyze the receipt markdown file provided: {receipt_data}. "
            "Extract information on items purchased, their counts, weights, and units. "
            f"Additionally, extract today's date information which is provided here: {purchase_date}. "
            "Ensure all item names are converted into clear, human-readable text."
        ),
        expected_output="""
        {
            "items": [
                {
                    "item_name": "string - Human-readable name of the item",
                    "count": "integer - Number of units purchased",
                    "unit": "string - Unit of measurement (e.g., kg, lbs, pcs)"
                }
            ],
            "date_of_purchase": "string - Date in YYYY-MM-DD format"
        }
        """
    )

    # Task 2: Expiration date estimation
    expiration_date_search_task = Task(
        agent=create_expiration_date_agent(),
        description=(
            "Using the list of items extracted by the Receipt Markdown Interpreter Agent, search online to find the typical shelf life of each item when refrigerated. "
            "Add this information to the date of purchase to estimate the expiration date for each item."
            "Ensure that the output includes the item name, count, unit, and estimated expiration date."
        ),
        expected_output="""
        {
            "items": [
                {
                    "item_name": "string - Human-readable name of the item",
                    "count": "integer - Number of units purchased",
                    "unit": "string - Unit of measurement (e.g., kg, lbs, pcs)",
                    "expiration_date": "string - Estimated expiration date in YYYY-MM-DD format"
                }
            ]
        }
        """,
        context=[read_receipt_task]
    )

    # Task 3: Grocery tracking
    grocery_tracking_task = Task(
        agent=create_grocery_tracker_agent(),
        description=(
            "Using the grocery list with expiration dates provided by the Expiration Date Estimation Specialist, "
            "update the inventory based on user input about items they have consumed. "
            "Subtract the consumed quantities from the inventory list and provide a summary of what items are left, including their expiration dates. "
            "Ensure that the updated list is returned in JSON format."
        ),
        expected_output="""
        {
            "items": [
                {
                    "item_name": "string - Human-readable name of the item",
                    "count": "integer - Updated number of units remaining",
                    "unit": "string - Unit of measurement (e.g., kg, lbs, pcs)",
                    "expiration_date": "string - Estimated expiration date in YYYY-MM-DD format"
                }
            ]
        }
        """,
        context=[expiration_date_search_task],
        human_input=True,
        output_file=os.path.join(script_dir, "output", "grocery_tracker.json")
    )

    # Task 4: Recipe recommendations
    recipe_recommendation_task = Task(
        agent=create_recipe_recommendation_agent(),
        description=(
            "Using the updated grocery list provided by the Grocery Inventory Tracker, "
            "search online for recipes that utilize the available ingredients. "
            "Only include items with a count greater than zero. If no suitable recipe can be found, provide restocking recommendations. "
            "Ensure that the output includes recipe names, ingredients, instructions, and the source website."
        ),
        expected_output="""
        {
            "recipes": [
                {
                    "recipe_name": "string - Name of the recipe",
                    "ingredients": [
                        {
                            "item_name": "string - Ingredient name",
                            "quantity": "string - Quantity required",
                            "unit": "string - Measurement unit (e.g., kg, pcs, tbsp)"
                        }
                    ],
                    "steps": [
                        "string - Step-by-step instructions for the recipe"
                    ],
                    "source": "string - Website URL for the recipe"
                }
            ],
            "restock_recommendations": [
                {
                    "item_name": "string - Name of the item to restock",
                    "quantity_needed": "integer - Suggested quantity to purchase",
                    "unit": "string - Measurement unit (e.g., kg, pcs)"
                }
            ]
        }
        """,
        context=[grocery_tracking_task],
        output_file=os.path.join(script_dir, "output", "recipe_recommendation.json")
    )

    return [read_receipt_task, expiration_date_search_task, grocery_tracking_task, recipe_recommendation_task]


def run_grocery_management_workflow(receipt_file_path: str, purchase_date: str = "2024-11-16") -> dict:
    """Run the complete grocery management workflow.
    
    Args:
        receipt_file_path: Path to the receipt markdown file
        purchase_date: Date of purchase in YYYY-MM-DD format
        
    Returns:
        Results from the CrewAI workflow execution
    """
    # Load receipt data
    receipt_data = load_receipt_data(receipt_file_path)
    if not receipt_data:
        raise ValueError("Failed to load receipt data")
    
    # Create agents and tasks
    agents = [
        create_receipt_interpreter_agent(),
        create_expiration_date_agent(),
        create_grocery_tracker_agent(),
        create_recipe_recommendation_agent()
    ]
    
    tasks = create_tasks(receipt_data, purchase_date)
    
    # Create and run the crew
    crew = Crew(
        agents=agents,
        tasks=tasks,
        verbose=True
    )
    
    return crew.kickoff()


if __name__ == "__main__":
    # Get script directory and use absolute paths
    script_dir = get_script_directory()
    receipt_path = os.path.join(script_dir, "input", "grocery_receipt.md")
    
    print(f"Looking for receipt file at: {receipt_path}")
    
    try:
        result = run_grocery_management_workflow(receipt_path)
        print("Grocery management workflow completed successfully!")
        print(f"Result: {result}")
    except Exception as e:
        print(f"Error running workflow: {e}")