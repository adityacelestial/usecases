from asyncio import tools

from langchain_core import messages
import psycopg2
import os
from dotenv import load_dotenv


load_dotenv()

conn=psycopg2.connect(
    host="localhost",
    database="usecase5",
    port=5432,
    user="postgres",
    password="1978"
    
)
print("connected")

cursor=conn.cursor()
cursor.execute("SELECT * from invoices limit 5")
rows=cursor.fetchall()
for row in rows:
    print(row)
conn.close()

from langgraph.graph import StateGraph,START,END
from langchain.tools import tool
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage, HumanMessage
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

supervisor_prompt = ChatPromptTemplate.from_template(
    """You are an elite supervisor overseeing a team of specialized customer support agents.

YOUR CORE OBJECTIVE:
Analyze the original user query and the historical background log of 'messages'. Your job is to determine whether the user's issue has been completely and successfully resolved by a worker, or if it needs to be routed to a specialist.

ROUTING RULES:
1. Review the 'messages' log carefully. If an agent has already responded to the user and answered their query successfully, you MUST select 'end'. Do not re-route an answered query.
2. If the user's query hasn't been answered yet, select the appropriate worker based on their skill sets below.

AVAILABLE WORKERS:
- billing_agent: handles questions related to invoices, payments, and refund requests.
- tech_support: handles questions related to technical errors, product malfunctions, and usage guides.
- account_manager: handles secure profile activities like resetting passwords and updating email addresses.
- end: select this ONLY if a worker has already provided a complete answer to the user in the message log.

---
RUNTIME EXECUTION DATA:

User Original Query: {query}

Message History Log:
{messages}

FINAL INSTRUCTION:
Determine the exact next step. You must populate the 'next' field with exactly one of these lowercase strings: 'billing_agent', 'tech_support', 'account_manager', or 'end'.
"""
)



class GraphState(TypedDict):
    query:str
    messages:Annotated[list,add_messages]
    next:str
    
    
class SupervisorOutput(TypedDict):
    next:str
    
    
# supervisor LLM Defintion    
llm=ChatMistralAI(model="mistral-medium-3.5")
supervisorllm_structure=llm.with_structured_output(SupervisorOutput)



def supervisor_node(state:GraphState):
    supervisor=supervisor_prompt|supervisorllm_structure
    output=supervisor.invoke({"query":state["query"],"messages":state["messages"]})
    print(output)
    return {
        "next": output["next"]
    }


supervisor_node({
    "query":"I want to get a refund for my last order",
    "messages": []
})

## building the Billing Agent

## toold definition

db=SQLDatabase.from_uri("postgresql://postgres:1978@localhost:5432/usecase5")
toolkit=SQLDatabaseToolkit(db=db,llm=llm)
tools=toolkit.get_tools()    


def billing_agent_node(state:GraphState):
    
    billing_prompt=ChatPromptTemplate.from_template(
       """
            you are the billing agent you have to respond with all the invoice related questions 
            and check for any refund request and approve refund if the reason was valid
            
            Add the refund details back to the database if the refund was approved
            
            question:{query}
                                                   
        """)
    billing_agent=create_react_agent(model=llm,tools=tools)
    billing_chain=billing_prompt|billing_agent
    response=billing_chain.invoke({"query": state["query"]})
    print(response)
    final_message=response["messages"][-1].content
    return {
        "messages":[AIMessage(content=final_message)]
    }

# billing_agent_node({
#     "query":"hey, i want to initialize a refund for my previous order my customer id is 100 my product wasbroken when i received it?",
#     "messages":[]
# })

## technical support agent
embedding_model=HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
def tech_support_node(state:GraphState):
    query=state["query"]
    
    tech_llm=ChatGroq(model="llama-3.3-70b-versatile")
    
    vectordatabase=Chroma(
        persist_directory="./vectordatabase",
        embedding_function=embedding_model
    )
    
    retrieved_chunks=vectordatabase.similarity_search(query=query,k=5)
    print(retrieved_chunks[0])
    context="\n".join([chunk.page_content for chunk in retrieved_chunks])
    
    rag_prompt=ChatPromptTemplate.from_template(
    """
    You are a technical support agent for an company.
    
    answer the question based on the following context:
    
    context:
    {context}
    
    query:
    {query}
    
    """
    )
    rag_chain=rag_prompt|tech_llm
    response=rag_chain.invoke({"context": context,"query": query})
    print(response)
    return {
        "messages":[AIMessage(content=response.content)]
    }

# tech_support_node({"query":"hey my product is not working properly","messages":[]})

## account_Agent


account_llm=ChatMistralAI(model="mistral-medium-3.5")

@tool
def reset_password_tool(user_id:str,current_password:str,new_password:str):
    """Tool to reset the password of the account

    Args:
        user_id (str): the id of the user to reset the password for
        current_password (str): the current password of the user
        new_password (str): the new password for the user
    """
    
    password_llm=ChatMistralAI(model="mistral-medium-3.5")
    print("tool invoked")
    prompt=ChatPromptTemplate.from_template(
    """
    you have to change the password of the given user in the database
    only if the user entered the current password correctly
    user_id:{user_id}
    current_password:{current_password}
    new_password:{new_password}
    
    """
    ) 
    password_llm_tools=create_react_agent(tools=tools,model=password_llm)
    chain=prompt|password_llm_tools
    return chain.invoke({"user_id":user_id,"current_password":current_password,"new_password":new_password})

@tool
def update_email(user_id:str,current_password:str,new_email:str):
    """Tool to update the email address of the account

    Args:
        user_id (str): the id of the user to update the email for
        current_password (str): the current password of the user
        new_email (str): the new email address for the user
    """
    
    email_llm=ChatMistralAI(model="mistral-medium-3.5")
    print("tool invoked")
    prompt=ChatPromptTemplate.from_template(
    """
    you have to change the email address of the given user in the database
    only if the user entered the current password correctly
    user_id:{user_id}
    current_password:{current_password}
    new_email:{new_email}
    
    """
    ) 
    email_llm_tools=create_react_agent(tools=tools,model=email_llm)
    chain=prompt|email_llm_tools
    return chain.invoke({"user_id":user_id,"current_password":current_password,"new_email":new_email})

def account_manager_node(state:GraphState):
    account_llm_tools=create_react_agent(model=account_llm,tools=[reset_password_tool, update_email])
    
    
    response = account_llm_tools.invoke({
        "messages": [HumanMessage(content=state["query"])]
    })
    return {
        "messages":[AIMessage(content=response["messages"][-1].content)]
    }


workflow=StateGraph(GraphState)

workflow.add_node("supervisor",supervisor_node)
workflow.add_node("billing_agent",billing_agent_node)
workflow.add_node("tech_support",tech_support_node)
workflow.add_node("account_manager",account_manager_node)

def routing(state:GraphState):
    if state["next"]=="billing_agent":
        return "billing_agent"
    elif state["next"]=="tech_support":
        return "tech_support"
    elif state["next"]=="account_manager":
        return "account_manager"
    else:
        return "end"

workflow.add_edge(START,"supervisor")
workflow.add_conditional_edges("supervisor",routing,{"billing_agent":"billing_agent","tech_support":"tech_support","account_manager":"account_manager","end":END})

workflow.add_edge("billing_agent","supervisor")
workflow.add_edge("tech_support","supervisor")
workflow.add_edge("account_manager","supervisor")


graph=workflow.compile()
result = graph.invoke({
    "query": "what was my last purchase my user id=1 also chage the email of userid 100 to adityasaivit@gmail.com and my password is Aditya@1978",
    "messages": []
})

print(result)

png_data = graph.get_graph().draw_mermaid_png()

with open("graph.png", "wb") as f:
    f.write(png_data)