from fastapi import FastAPI, Header, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from backend.rag_engine import load_vectorstore, rebuild_index
import threading
import os

app = FastAPI(title="API RAG Puls-Events", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

REBUILD_API_KEY = "changeme"

rebuild_status = {
    "running": False,
    "progress": 0,
    "message": "Prêt",
    "error": None
}
status_lock = threading.Lock()

print("Chargement de l'index FAISS...")
vectorstore = load_vectorstore(index_path="vector_db/faiss_index")
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Une seule déclaration, avec base_url
llm = Ollama(
    model="gemma2:2b",
    temperature=0.2,
    base_url="http://ollama:11434",
    num_predict=150,
    stop=["\n\n", "Human:", "System:"]
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant de Puls-Events.
Réponds UNIQUEMENT avec les informations du contexte.
Sois très concis (3 phrases maximum).
Si tu ne trouves pas l'information, réponds exactement : "Je n'ai pas trouvé d'événement correspondant."

Contexte :
{context}"""),
    ("human", "{question}")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def get_rag_chain():
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

rag_chain = get_rag_chain()
print("API prête.")

# --- Modèles ---
class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    question: str
    reponse: str

class RebuildStatus(BaseModel):
    running: bool
    progress: int
    message: str
    error: str | None = None

def progress_callback(progress: int, message: str):
    with status_lock:
        rebuild_status["progress"] = progress
        rebuild_status["message"] = message

def run_rebuild():
    global vectorstore, retriever, rag_chain
    try:
        with status_lock:
            rebuild_status.update({
                "running": True,
                "progress": 0,
                "message": "Démarrage...",
                "error": None
            })

        new_vectorstore = rebuild_index(
            json_path="data/evenements_preprocessed.json",
            index_path="vector_db/faiss_index",
            progress_callback=progress_callback,
            batch_size=500
        )

        vectorstore = new_vectorstore
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        rag_chain = get_rag_chain()

        with status_lock:
            rebuild_status.update({
                "running": False,
                "progress": 100,
                "message": "Index reconstruit avec succès"
            })

    except Exception as e:
        with status_lock:
            rebuild_status.update({
                "running": False,
                "progress": 0,
                "message": "Erreur",
                "error": str(e)
            })

# --- Endpoints ---
@app.get("/")
def root():
    index_file = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "API RAG Puls-Events"}

@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide")
    reponse = rag_chain.invoke(request.question)
    return AnswerResponse(question=request.question, reponse=reponse)

@app.post("/rebuild")
def rebuild(background_tasks: BackgroundTasks, x_api_key: str = Header(None)):
    if x_api_key != REBUILD_API_KEY:
        raise HTTPException(status_code=403, detail="Clé API invalide")
    if rebuild_status["running"]:
        raise HTTPException(status_code=409, detail="Un rebuild est déjà en cours")

    background_tasks.add_task(run_rebuild)
    return {"status": "Rebuild démarré", "message": "Consultez GET /rebuild/status"}

@app.get("/rebuild/status", response_model=RebuildStatus)
def get_rebuild_status():
    with status_lock:
        return RebuildStatus(**rebuild_status)
