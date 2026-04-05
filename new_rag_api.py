from fastapi import FastAPI, File, UploadFile, Form
from dotenv import load_dotenv
load_dotenv()
from fastapi.middleware.cors import CORSMiddleware
import os
import tempfile
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

# Import embedding from backend — no duplicate initialization
from new_rag_back import preprocess, workflow, embedding

app = FastAPI()

# ← ADD THIS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/ask")
async def ask(file: UploadFile = File(...), query: str = Form(...)):

    # Save uploaded file to a temp file on the API server side
    extension = os.path.splitext(file.filename)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
        tmp.write(await file.read())
        path = tmp.name

    try:
        splitted_doc = preprocess(path)

        vector_db = FAISS.from_documents(splitted_doc, embedding)

        # FIX: correct way to pass k in FAISS retriever
        retriever = vector_db.as_retriever(search_kwargs={"k": 3})

        bm25 = BM25Retriever.from_documents(splitted_doc)
        bm25.k = 3

        result = workflow.invoke({
            "query": query,
            "retriever": retriever,
            "bm25": bm25,
        },config={"configurable": {"thread_id": "1"}})

        return {"answer": result["answer"]}

    finally:
        # Clean up temp file after processing
        os.remove(path)