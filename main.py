import os
import time
import logging
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_xai import ChatXAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()  # reads PINECONE_API_KEY, INDEX_NAME, XAI_API_KEY from .env

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rag-api")

# ---------- RAG components ----------
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
llm = ChatXAI(model="grok-4", api_key=os.getenv("XAI_API_KEY"))
vectorstore = PineconeVectorStore(index_name=os.getenv("INDEX_NAME"), embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context.
    If the answer is not in the context, say you don't know.
    {context}

    Question: {question}

    Provide a detailed answer:"""
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# ---------- Pydantic models ----------
class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Your question about the document")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


class IngestRequest(BaseModel):
    file_path: str = Field("data/Expense_Tracker_Project_Report_Nimisha.docx", description="Path to a .docx file")
    reset: bool = Field(False, description="Delete all existing vectors before ingesting")


class IngestResponse(BaseModel):
    file: str
    chunks: int
    seconds: float


# ---------- FastAPI ----------
app = FastAPI(title="RAG API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest):
    if not os.path.exists(request.file_path):
        raise HTTPException(status_code=404, detail=f"File not found: {request.file_path}")

    start = time.time()
    try:
        if request.reset:
            try:
                vectorstore.delete(delete_all=True)
                logger.info("Cleared all existing vectors")
            except Exception as e:
                logger.warning(f"Nothing to clear: {e}")

        elements = UnstructuredLoader(request.file_path).load()
        full_text = "\n\n".join(e.page_content for e in elements)

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        file_name = os.path.basename(request.file_path)
        chunks = splitter.create_documents([full_text], metadatas=[{"source": file_name}])

        ids = [f"{file_name}-{i}" for i in range(len(chunks))]  # same ids every run = no duplicates
        vectorstore.add_documents(chunks, ids=ids)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    seconds = round(time.time() - start, 2)
    logger.info(f"Ingested {file_name}: {len(chunks)} chunks in {seconds}s")
    return IngestResponse(file=file_name, chunks=len(chunks), seconds=seconds)


@app.post("/query", response_model=AskResponse)
def query(request: AskRequest):
    start = time.time()
    try:
        docs = retriever.invoke(request.question)
        messages = prompt_template.format_messages(
            context=format_docs(docs), question=request.question
        )
        response = llm.invoke(messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline failed: {e}")

    logger.info(f"Q: {request.question!r} answered in {round(time.time() - start, 2)}s")
    return AskResponse(
        question=request.question,
        answer=response.content,
        sources=[d.page_content[:200] for d in docs],
    )