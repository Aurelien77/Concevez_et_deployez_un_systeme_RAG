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
import re

app = FastAPI(title="API RAG Puls-Events", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Configuration ===
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

REBUILD_API_KEY = "changeme"
SCORE_THRESHOLD = 0.2
MAX_RESPONSE_LENGTH = 350

rebuild_status = {
    "running": False,
    "progress": 0,
    "message": "Prêt",
    "error": None
}
status_lock = threading.Lock()

# === Chargement RAG (robuste pour les tests) ===
print("Chargement de l'index FAISS...")
try:
    vectorstore = load_vectorstore(index_path="vector_db/faiss_index")
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 3, "score_threshold": SCORE_THRESHOLD}
    )
except Exception as e:
    print(f"Index non chargé (mode test) : {e}")
    vectorstore = None
    retriever = None

# === LLM Ollama ===
llm = Ollama(
    model="gemma2:9b",
    temperature=0.1,
    base_url="http://ollama:11434",
    num_predict=200
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant de Puls-Events.
Utilise UNIQUEMENT le contexte ci-dessous pour répondre.
Si le contexte contient des événements pertinents, liste-les clairement.
Si aucun événement ne correspond, réponds uniquement : "Je n'ai pas trouvé d'événement correspondant."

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

rag_chain = get_rag_chain() if retriever is not None else None
print("API prête.")

# === Messages simples ===
MESSAGES_SIMPLES = {
    "bonjour": "Bonjour ! Je suis l'assistant de Puls-Events. Comment puis-je vous aider à trouver un événement culturel ?",
    "bonsoir": "Bonsoir ! Que recherchez-vous comme événement ?",
    "salut": "Salut ! Comment puis-je vous aider ?",
    "hello": "Hello ! What cultural event are you looking for?",
    "hey": "Hey ! Que puis-je faire pour vous ?",
    "coucou": "Coucou ! Que puis-je faire pour vous ?",
    "au revoir": "Au revoir ! À bientôt sur Puls-Events.",
    "aurevoir": "Au revoir ! N'hésitez pas à revenir.",
    "bye": "Bye ! See you soon.",
    "à plus": "À plus !",
    "a plus": "À plus !",
    "merci": "De rien ! N'hésitez pas si vous avez d'autres questions.",
    "merci beaucoup": "Avec plaisir !",
    "thanks": "You're welcome!",
    "ok": "D'accord. Que souhaitez-vous rechercher ?",
    "okay": "D'accord. Que souhaitez-vous rechercher ?",
    "d'accord": "Très bien. Quelle est votre demande ?",
    "oui": "Que puis-je faire pour vous ?",
    "non": "Pas de problème. Comment puis-je vous aider ?",
    "ça va": "Ça va bien, merci ! Et vous, vous cherchez un événement ?",
    "ca va": "Ça va bien, merci ! Que recherchez-vous ?",
    "cool": "Content de l'entendre ! Que puis-je faire pour vous ?",
    "super": "Super ! Que recherchez-vous ?",
    "parfait": "Parfait. Que puis-je faire pour vous ?",
}

def est_message_simple(message: str) -> tuple[bool, str]:
    msg = message.lower().strip()
    for char in "!?.,;:":
        msg = msg.replace(char, "")
    msg = msg.strip()

    if msg in MESSAGES_SIMPLES:
        return True, MESSAGES_SIMPLES[msg]

    if len(msg.split()) <= 2:
        for key, reponse in MESSAGES_SIMPLES.items():
            if key in msg:
                return True, reponse

    return False, ""

def clean_response(text: str) -> str:
    if not text:
        return "Je n'ai pas trouvé d'événement correspondant."

    if "Réponse :" in text:
        text = text.split("Réponse :")[-1]

    lines = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        lower = line.lower()
        if any(kw in lower for kw in [
            "contexte", "question", "tu es", "réponds uniquement",
            "sois très concis", "si le contexte", "réponse", "human:", "system:"
        ]):
            continue
        lines.append(line)

    result = " ".join(lines).strip()
    result = re.sub(r'\s+', ' ', result)
    result = result.strip(" .")

    if len(result) < 12:
        return "Je n'ai pas trouvé d'événement correspondant."

    if len(result) > MAX_RESPONSE_LENGTH:
        result = result[:MAX_RESPONSE_LENGTH].rsplit(" ", 1)[0] + "..."

    if "je n'ai pas trouvé" in result.lower() and len(result) < 80:
        return "Je n'ai pas trouvé d'événement correspondant."

    return result

# === Modèles ===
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

# === Rebuild ===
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
        retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": 3, "score_threshold": SCORE_THRESHOLD}
        )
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

# === Endpoints de debug ===
@app.get("/debug/{question:path}")
def debug_retrieval(question: str):
    if retriever is None:
        return {"erreur": "Retriever non initialisé"}
    docs = retriever.invoke(question)
    return {
        "question": question,
        "nb_docs_trouves": len(docs),
        "seuil": SCORE_THRESHOLD,
        "documents": [
            {
                "contenu": doc.page_content[:400],
                "metadata": doc.metadata
            }
            for doc in docs
        ]
    }

@app.get("/debug-raw/{question:path}")
def debug_raw(question: str):
    if rag_chain is None:
        return {"erreur": "Chaîne RAG non initialisée"}
    try:
        raw = rag_chain.invoke(question)
        cleaned = clean_response(raw)
        return {
            "question": question,
            "reponse_brute": raw,
            "reponse_nettoyee": cleaned
        }
    except Exception as e:
        return {"erreur": str(e)}

# === Endpoints principaux ===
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

    question = request.question.strip()

    est_simple, reponse_simple = est_message_simple(question)
    if est_simple:
        return AnswerResponse(question=question, reponse=reponse_simple)

    if rag_chain is None:
        return AnswerResponse(question=question, reponse="Je n'ai pas trouvé d'événement correspondant.")

    try:
        raw_response = rag_chain.invoke(question)
        reponse = clean_response(raw_response)
    except Exception as e:
        print(f"Erreur RAG : {e}")
        reponse = "Je n'ai pas trouvé d'événement correspondant."

    return AnswerResponse(question=question, reponse=reponse)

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