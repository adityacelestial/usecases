from mem0 import Memory
import os
from dotenv import load_dotenv

load_dotenv()

config={
    "llm":{
        "provider":"groq",
        "config":{
            "model":"meta-llama/llama-4-scout-17b-16e-instruct",
            "api_key":os.getenv("GROQ_API_KEY")
        }
    },
    "embedder":{
    
        "provider":"huggingface",
        "config":{
            "model":"multi-qa-MiniLM-L6-cos-v1"
        }
    },
    "vector_store":{
        "provider":"chroma",
        "config":{
            "collection_name":"assistant_memory",
            "path":"./chroma_db"
        }
    }
}
client=Memory.from_config(config)

# messages = [

# ]

# client.add(messages,user_id="aditya")

# print(client.search(query="What is my name?", filters={"user_id":"aditya"}))

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser





def call_llm(query,user_id):
    
    results=client.search(query,filters={"user_id":user_id})
    print(results)
    memory="\n".join([result["memory"] for result in results["results"]])
    
    print(memory)
    
    prompt=ChatPromptTemplate.from_template(
    """
        just answer the query with the following info
        user: {user_id} 
        
        {memory}
        
        Query:
        {query}
       
    """
    )    
    llm=ChatMistralAI(model="mistral-medium-3.5")
    
    chain=prompt|llm|StrOutputParser()
    
    output=chain.invoke({"user_id":user_id,"memory":memory,"query":query})
    client.add([{"role":"assistant","content":output}],user_id=user_id)

    return output



if __name__=="__main__":
    
    while(True):
        inp=input("Enter query:")
        if(inp=="exit"):
            break
        client.add([{"role":"user","content":inp}],user_id="adi")
        output=call_llm(inp,"adi")
        print(output+"n\n")

print("You exited the chatbot")