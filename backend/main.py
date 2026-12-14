from fastapi import FastAPI, Header, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from backend.rag_engine import load_vectorstore, rebuild_index
import threading
import os
import re

app = FastAPI(
    title="API RAG Puls-Events",
    version="1.0",
    description="Assistant culturel intelligent basé sur RAG (FAISS + Ollama)",
)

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
SCORE_THRESHOLD = 0.1
MAX_RESPONSE_LENGTH = 350

rebuild_status = {
    "running": False,
    "progress": 0,
    "message": "Prêt",
    "error": None
}
status_lock = threading.Lock()

# === Chargement RAG ===
print("Chargement de l'index FAISS...")
try:
    vectorstore = load_vectorstore(index_path="./vector_db/faiss_index")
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
    num_predict=400
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant de Puls-Events.
Utilise UNIQUEMENT le contexte ci-dessous pour répondre.

Règles :
- Si on te demande une liste, présente chaque événement clairement avec :
  • Nom
  • Lieu
  • Date (si disponible)
- Si plusieurs événements sont présents, liste-les un par un.
- Si aucune information pertinente n'est dans le contexte, réponds uniquement : "Je n'ai pas trouvé d'événement correspondant."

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
    "test": "Oui ?  Que puis-je faire pour vous ?", 
    "Test": "Oui ?  Que puis-je faire pour vous ?", 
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

    if len(result) > MAX_RESPONSE_LENGTH:
        result = result[:MAX_RESPONSE_LENGTH].rsplit(" ", 1)[0] + "..."

    if "je n'ai pas trouvé" in result.lower() and len(result) < 80:
        return "Je n'ai pas trouvé d'événement correspondant."

    return result

def build_search_logs(question: str, docs_with_scores) -> list[str]:
    logs = []
    logs.append(f"Question : {question}")
    logs.append(f"Seuil de score : {SCORE_THRESHOLD}")
    logs.append(f"Documents trouvés : {len(docs_with_scores)}")

    if not docs_with_scores:
        logs.append("Aucun document au-dessus du seuil.")
        return logs

    for i, (doc, score) in enumerate(docs_with_scores, 1):
        titre = doc.metadata.get("titre", "Sans titre")
        ville = doc.metadata.get("ville", "")
        extrait = doc.page_content[:140].replace("\n", " ")
        logs.append(f"[{i}] {titre} ({ville}) — score: {score:.3f}")
        logs.append(f"    → {extrait}...")

    return logs

def construire_question_enrichie(question: str, historique: list) -> str:
    """Construit une question enrichie pour le LLM."""
    if not historique:
        return question

    dernier_contexte = ""
    for msg in reversed(historique):
        if msg.get("role") == "assistant":
            dernier_contexte = msg.get("content", "")[:300]
            break

    if dernier_contexte:
        return f"Contexte précédent : {dernier_contexte}\n\nQuestion actuelle : {question}"
    return question

# === Modèles ===
class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        example="Quels concerts de jazz à Paris prochainement ?",
        description="Question posée à l'assistant culturel"
    )
    historique: list[dict] = Field(
        default_factory=list,
        description="Historique des derniers messages"
    )

class AnswerResponse(BaseModel):
    question: str
    reponse: str
    logs: list[str] = Field(default_factory=list, description="Logs de recherche vectorielle")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "concerts jazz Paris",
                "reponse": "Voici les concerts de jazz trouvés à Paris...",
                "logs": [
                    "Question : concerts jazz Paris",
                    "Documents trouvés : 2",
                    "[1] Jazz Festival Paris — score: 0.87"
                ]
            }
        }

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
@app.get("/debug/{question:path}", tags=["Debug"])
def debug_retrieval(question: str):
    """Affiche les documents retournés par le retriever pour une question donnée."""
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

@app.get("/debug-raw/{question:path}", tags=["Debug"])
def debug_raw(question: str):
    """Affiche la réponse brute du LLM et la version nettoyée."""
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
@app.get("/", tags=["Root"])
def root():
    """Sert la page frontend ou un message de statut."""
    index_file = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "API RAG Puls-Events"}

@app.post(
    "/ask",
    response_model=AnswerResponse,
    summary="Poser une question à l'assistant",
    description="Détecte les messages simples ou lance une recherche RAG + génération via Ollama. Retourne la réponse nettoyée et les logs de recherche.",
    tags=["Chat"]
)
def ask_question(request: QuestionRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide")

    question = request.question.strip()

    question_pour_llm = construire_question_enrichie(question, request.historique)

    print("=== QUESTION POUR LLM ===", flush=True)
    print(question_pour_llm, flush=True)
    print("=========================", flush=True)

    est_simple, reponse_simple = est_message_simple(question)
    if est_simple:
        return AnswerResponse(
            question=question,
            reponse=reponse_simple,
            logs=["Message simple détecté — pas de recherche."]
        )

    if rag_chain is None or vectorstore is None:
        return AnswerResponse(
            question=question,
            reponse="Je n'ai pas trouvé d'événement correspondant.",
            logs=["Vectorstore non disponible."]
        )

    try:
        requete_recherche = question
        if request.historique:
            for msg in reversed(request.historique):
                if msg.get("role") == "user" and len(msg.get("content", "").strip()) > 8:
                    requete_recherche = msg.get("content", "").strip() + " " + question
                    break

        print("=== REQUÊTE RECHERCHE ===", flush=True)
        print(requete_recherche, flush=True)
        print("=========================", flush=True)

        docs_with_scores = vectorstore.similarity_search_with_score(requete_recherche, k=5)
        docs_with_scores = [
            (doc, score) for doc, score in docs_with_scores
            if score >= SCORE_THRESHOLD
        ][:3]

        search_logs = build_search_logs(question, docs_with_scores)

        docs = [doc for doc, _ in docs_with_scores]
        context = format_docs(docs)

        raw_response = llm.invoke(
            prompt.format(context=context, question=question_pour_llm)
        )
        reponse = clean_response(raw_response)

    except Exception as e:
        print(f"Erreur RAG : {e}")
        reponse = "Je n'ai pas trouvé d'événement correspondant."
        search_logs = [f"Erreur pendant la recherche : {str(e)}"]

    return AnswerResponse(question=question, reponse=reponse, logs=search_logs)

@app.post("/rebuild", tags=["Admin"])
def rebuild(background_tasks: BackgroundTasks, x_api_key: str = Header(None)):
    """Lance la reconstruction de l'index FAISS (nécessite une clé API)."""
    if x_api_key != REBUILD_API_KEY:
        raise HTTPException(status_code=403, detail="Clé API invalide")
    if rebuild_status["running"]:
        raise HTTPException(status_code=409, detail="Un rebuild est déjà en cours")

    background_tasks.add_task(run_rebuild)
    return {"status": "Rebuild démarré", "message": "Consultez GET /rebuild/status"}

@app.get("/rebuild/status", response_model=RebuildStatus, tags=["Admin"])
def get_rebuild_status():
    """Retourne l'état actuel de la reconstruction de l'index."""
    with status_lock:
        return RebuildStatus(**rebuild_status)

@app.get("/metadata", tags=["Monitoring"])
def get_metadata():
    """
    Métadonnées techniques de l'API et de l'index.
    Utile pour le monitoring et la documentation.
    """
    nb_docs = 0
    if vectorstore is not None:
        try:
            nb_docs = vectorstore.index.ntotal
        except Exception:
            nb_docs = "inconnu"

    return {
        "api_version": "1.0",
        "modele_llm": "gemma2:9b",
        "modele_embedding": "mistral-embed",
        "score_threshold": SCORE_THRESHOLD,
        "k": 3,
        "nb_documents_indexes": nb_docs,
        "index_path": "./vector_db/faiss_index",
        "ollama_url": "http://ollama:11434",
        "endpoints": [
            "/ask",
            "/rebuild",
            "/rebuild/status",
            "/debug/{question}",
            "/debug-raw/{question}",
            "/metadata"
        ]
    }