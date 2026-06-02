from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_tavily import TavilySearch
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool
import numexpr

from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_mistralai import ChatMistralAI
from pprint import pprint
import os 
from dotenv import load_dotenv

load_dotenv()
## for ReACT agent we have to generate res


# Define the LLM
llm = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0
)
# llm=ChatGroq(model="llama-70b-versatile")

## define tools

#tavily tool

tavily_tool=TavilySearch(max_results=3)

#wikipedia toool
wikipedia_api_wrapper=WikipediaAPIWrapper(lang="en",top_k_results=3)
wikipedia_tool=WikipediaQueryRun(api_wrapper=wikipedia_api_wrapper)

# print(wikipedia_tool.invoke("What is the capital of France?"))
# calculator tool

@tool 
def custom_wikipedia_tool(query:str):
    """
    
        wikipedia tool that query the wikipedia api and return the summary of the topic in question

    Args:
        query (str): The search query for Wikipedia
    """

    wiki=wikipedia_tool.invoke(query)
    print(wiki)
    return wiki

@tool
def calculator(expression:str):
    """
    safely executes the mathematical expressions

    Args:
        expression (str): Mathematical expression in string format to evaluate
    """
    
    result=numexpr.evaluate(expression)
    
    return str(result)

 
@tool
def code_executer(code:str):
    """
    Executes the provided code in a safe environment and returns the output.

    Args:
        code (str): The code to be executed.
    """
    # Define a function to execute code in a separate process
    try:
        exec_globals = {}
        exec(code, exec_globals)
        output = exec_globals
    except Exception as e:
        output = f"Error: {str(e)}"
    return output

tools=[tavily_tool,custom_wikipedia_tool,calculator,code_executer]
agent=llm.bind_tools(tools)



agent=create_agent(
    model=llm,
    tools=tools,
    middleware=[ModelCallLimitMiddleware(run_limit=10)]
)

result=agent.invoke({"messages":[("user","keep searching until u find 100 facts on india")]})

print(result)
pprint(result)