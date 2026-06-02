from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph,START,END
from pydantic import BaseModel,Field
from typing import TypedDict
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()


class GraphState(TypedDict):
    question:str
    documents:list
    generation:str
    web_search:str
    new_question:str

embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore=Chroma(collection_name="fastapi_docs",persist_directory="../database/fastapi_docs_embeddings",embedding_function=embedding_model)

retriever=vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3},
    
)

def retriever_fn(state:GraphState):
    
    question=state["question"]
    
    docs=retriever.invoke(question)
    
    return {"question":question,"documents":docs}


retrieved_docs=retriever_fn({"question":"what is chatgpt?"})

class GradeDocument(BaseModel):
    binary_score:str=Field(
        description="Relevance Score 'Yes' or 'No'"
        )

llm=ChatGroq(model="llama-3.3-70b-versatile")

llm_structured=llm.with_structured_output(GradeDocument)

grading_prompt=ChatPromptTemplate.from_template("""
You are a grader assessing relevance of a retrieved document
to a user question.

Retrieved document:
{document}

User question:
{question}

If the document is relavent to answer the question,
respond with only:

yes

Otherwise respond with only:

no
""")

grading_chain=grading_prompt | llm_structured

def grading_fn(state:GraphState):
    
    question=state["question"]
    documents=state["documents"]
    filtered_docs=[]
    for doc in documents:
        grade=grading_chain.invoke({"question":question,"document":doc.page_content})
        print(grade.binary_score)
        if grade.binary_score=="yes":
            print("document was relavent")
            filtered_docs.append(doc.page_content)
        else:
            print("document was irrrelavent")
    if len(filtered_docs)==0:
        return {
            "question":question,
            "web_search":"yes"
            }
    else:
        return {
            "question":question,
            "documents":filtered_docs,
            "web_search":"no"
        }
            

grading=grading_fn(retrieved_docs)


generate_prompt=ChatPromptTemplate.from_template(
    """
    You are a FastAPI expert assistant.
    Answer the question based on the provided context.
    
    context:
    {documents}
    
    question:
    {question}
    """
)


generation_chain=generate_prompt|llm|StrOutputParser()

def generation_fn(state:GraphState):
    
    question=state["question"]
    context_docs=state["documents"]
    text_only=[context_doc for context_doc in context_docs]
    response=generation_chain.invoke({"question":question,"documents":"\n".join(text_only)})
    print(response)
    print("----ANSWER GENERATED----")
    return {"generation":response}
print(grading)

    

rewrite_prompt=ChatPromptTemplate.from_template("""
You are a query rewriter for a retrieval system.

Your task is to rewrite the user's question to improve
document retrieval accuracy.

Rules:
- Preserve original meaning
- Make the query more specific
- Add relevant technical keywords if needed
- Remove ambiguity
- Keep it concise

Original question:
{question}

Rewritten question:
""")

rewrite_chain=rewrite_prompt|llm|StrOutputParser()

web_search_tool=TavilySearchResults(max_results=5)

def rewrite_query(state:GraphState):
    question=state["question"]
    
    response=rewrite_chain.invoke({"question":question})
    
    return {"new_question":response}


def web_search(state:GraphState):
    question=state["new_question"]
    
    docs=web_search_tool.invoke(question)
    
    web_results=[doc["content"] for doc in docs]

    return {"question":question,"documents":web_results}


grade_web_prompt=ChatPromptTemplate.from_template(
    """
    You are a grader assessing relevance of web search results
    to a user question.

    Web search result:
    {document}

     User question:
     {question}

     If the web search results are sufficient to answer the question,
     respond with only:

     yes

     Otherwise respond with only:

     no
     """
)
class GradeWebResults(BaseModel):
    binary_score:str=Field("Relavence sore 'yes' or 'no'")


llm_web_grade=llm.with_structured_output(GradeWebResults)

web_grade_chain=grade_web_prompt|llm_web_grade


def grade_web_results(state):
    
    question=state["question"]
    documents=state["documents"]
    
    good_results=[]
    
    for doc in documents:
        grade=web_grade_chain.invoke({"question":question,"document":doc})
        if grade.binary_score=="yes":
            good_results.append(doc)
            print("WEb Relavent")
        else:
            print("web irrelavent")
            
            
    if len(good_results)==0:
        return {
            "question":"question",
            "web_search_quality":"fail"
        }
    else:
        return {
            "question":question,
            "documents":good_results,
            "web_search_quality":"pass"
        }
    
def not_found_in_internet(state:GraphState):
    return {"generation":"Sorry, I could not find relevant information in the internet to answer your question."}


workflow=StateGraph(GraphState)

workflow.add_node("retrieval",retriever_fn)

workflow.add_node("grading_documents",grading_fn)

workflow.add_node("rewrite_query",rewrite_query)

workflow.add_node("web_search",web_search)

workflow.add_node("generate",generation_fn)
workflow.add_node("grade_web_results",grade_web_results)
workflow.add_node("not_found_in_internet",not_found_in_internet)


def decide_to_generate(state):

    print("---ASSESS GRADED DOCUMENTS---")

    if state["web_search"] == "yes":

        print("---DECISION: WEB SEARCH---")

        return "rewrite_query"

    else:

        print("---DECISION: GENERATE---")

        return "generate"


def decide_to_grade_web_results(state):
    
    if state["web_search_quality"]=="pass":
        return "generate"
    else:
        return "not_found_in_internet"


workflow.add_edge(START,"retrieval")
workflow.add_edge("retrieval","grading_documents")
workflow.add_conditional_edges(
    "grading_documents",
    decide_to_generate,
    {
        "rewrite_query": "rewrite_query",
        "generate": "generate"
    }
)

workflow.add_edge(
    "rewrite_query",
    "web_search"
)
workflow.add_edge(
    "web_search",
    "grade_web_results"
)

workflow.add_conditional_edges(
    "grade_web_results",
    decide_to_grade_web_results,
    {
        "generate":"generate",
        "not_found_in_internet":"not_found_in_internet"
    }
)

workflow.add_edge(
    "generate",
    END
)
workflow.add_edge(
    "not_found_in_internet",
    END
)
app = workflow.compile()

response = app.invoke({"question": "routes in chatgpt?"})
print(app.get_graph().draw_mermaid())
png_data = app.get_graph().draw_mermaid_png()

with open("crag_graph.png", "wb") as f:
    f.write(png_data)

print("Graph saved!")
print("\n\n")
print(response)
print(response["generation"])