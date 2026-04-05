from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv  
from typing import Annotated
from langgraph.graph import add_messages
from langchain_community.document_loaders import (
    PyPDFLoader,
    PyMuPDFLoader,
    Docx2txtLoader,
    CSVLoader,
    TextLoader,
    WebBaseLoader,
    UnstructuredImageLoader,
    UnstructuredPDFLoader
)
load_dotenv()
import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List, Any, Dict
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from langgraph.graph import StateGraph, END, START
from typing import TypedDict
import time

# =============================    LLM CALLS ======================================

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7,
)
model_text = ChatHuggingFace(llm=llm)

# Single embedding instance — imported by rag_api.py too
embedding = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

#========================    TEXT INGESTION =================================================

def ingestion(path):
    file_type = path.split(".")[-1].lower()
    if file_type == "pdf":
        loader = PyMuPDFLoader(path)
        documents = loader.load()
    elif file_type == "docx":
        loader = Docx2txtLoader(path)
        documents = loader.load()
    elif file_type == "csv":
        loader = CSVLoader(path)
        documents = loader.load()
    elif file_type == "txt":
        loader = TextLoader(path)
        documents = loader.load()
    elif file_type in ["png", "jpg", "jpeg"]:
        loader = UnstructuredImageLoader(path)
        documents = loader.load()
    elif file_type == "ocr":
        loader = UnstructuredPDFLoader(path)
        documents = loader.load()
    elif path.startswith("http"):
        loader = WebBaseLoader(path)
        documents = loader.load()
    else:
        raise ValueError("Unsupported file format")
    return documents

#=======================     CLEANING ====================================================

def cleaning(documents):
    cleaned_docs = []
    for doc in documents:
        text = doc.page_content
        text = re.sub(r'Page\s+\d+', ' ', text)
        text = re.sub(r'^\s*\d+\s*$', ' ', text, flags=re.MULTILINE)
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        cleaned_docs.append(
            Document(
                page_content=text,
                metadata=doc.metadata
            )
        )
    return cleaned_docs

#=======================     PREPROCESS =========================

def preprocess(path):
    docs = ingestion(path=path)
    clean_text = cleaning(docs)
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    splitted_doc = splitter.split_documents(clean_text)
    return splitted_doc

#===================== STATE CREATION =============================

class state(TypedDict):
    query: str
    multi_queries_result: List[str]
    merged_docs: List[Dict]
    reranked: List[Dict]
    retriever: Any
    bm25: Any
    context: str
    answer: str

# ===================== MULTI QUERY ==========================

class QueryList(BaseModel):
    queries: List[str] = Field(description="List of exactly 3 search queries")

parser = PydanticOutputParser(pydantic_object=QueryList)

def multi_query(question):
    prompt = PromptTemplate(
        template="""
You are a query expansion assistant.

Generate exactly 3 different search queries 
to retrieve relevant documents.

Question: {question}

{format_instructions}
""",
        input_variables=["question"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        },
    )
    chain = prompt | model_text | parser
    result = chain.invoke({"question": question})
    return result.queries

#======================    HYBRID SEARCH     ====================

def hybrid_search(state, query):
    all_docs = []
    retriever = state["retriever"]
    bm25_retrive = state["bm25"]

    vector_docs = retriever.invoke(query)
    for doc in vector_docs:
        all_docs.append({"doc": doc, "retriver": "vector", "query": query})

    bm25_docs = bm25_retrive.invoke(query)
    for doc in bm25_docs:
        all_docs.append({"doc": doc, "retriver": "bm25", "query": query})

    return all_docs

#=====================     MULTI QUERY RETRIEVAL ==========================

def multi_query_retrival(state):
    query = state["query"]
    docs = []
    queries = multi_query(query)
    for que in queries:
        res = hybrid_search(state, que)
        docs.extend(res)
    return {"multi_queries_result": docs}

# =========================  MERGE DOCS ========================

def merging(state):
    docs = state["multi_queries_result"]
    merged = {}
    for item in docs:
        doc = item["doc"]
        query = item["query"]
        retriver = item["retriver"]
        doc_id = hash(doc.page_content)
        if doc_id not in merged:
            merged[doc_id] = {
                "doc": doc,
                "query": set(),
                "retriver": set(),
                "count": 0
            }
        merged[doc_id]["query"].add(query)
        merged[doc_id]["retriver"].add(retriver)
        merged[doc_id]["count"] += 1
    return {"merged_docs": list(merged.values())}

# ======================== RE-RANKING =================================

def re_ranking(state):
    reranked = []
    docs = state["merged_docs"]
    for item in docs:
        score = 0
        score += item["count"] * 2
        score += 3 if len(item["retriver"]) > 1 else 1
        score += len(item["query"])
        reranked.append({
            "doc": item["doc"],
            "score": score,
            "meta_info": {
                "query": item["query"],
                "retriver": item["retriver"],
                "count": item["count"]
            }
        })
    final = sorted(reranked, key=lambda x: x["score"], reverse=True)
    return {"reranked": final}

#============================ CONTEXT ==================================

def context_builder(state):
    docs = state["reranked"]
    context_list = docs[:3]
    return {"context": " \n ".join([item["doc"].page_content for item in context_list])}

#=========================== ANSWER =========================================

strparser = StrOutputParser()

def answer_generator(state):
    query = state["query"]
    context = state["context"]
    prompt = PromptTemplate(
        template="""You are a RAG assistant.

Answer ONLY using provided context.
If answer not in context say "Not found in context"

Query: {query}

Context:
{context}""",
        input_variables=["query", "context"]
    )
    chain = prompt | model_text | strparser
    result = chain.invoke({"query": query, "context": context})
    return {"answer": result}

#===============================  GRAPH CREATION ============================

graph = StateGraph(state)

graph.add_node("multi_query_retrival", multi_query_retrival)
graph.add_node("merging", merging)
graph.add_node("re_ranking", re_ranking)
graph.add_node("context_builder", context_builder)
graph.add_node("answer_generator", answer_generator)

graph.add_edge(START, "multi_query_retrival")
graph.add_edge("multi_query_retrival", "merging")
graph.add_edge("merging", "re_ranking")
graph.add_edge("re_ranking", "context_builder")
graph.add_edge("context_builder", "answer_generator")
checkpointer=InMemorySaver()
workflow = graph.compile(checkpointer=checkpointer)