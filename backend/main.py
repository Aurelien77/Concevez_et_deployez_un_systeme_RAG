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
from datetime import datetime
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
MAX_RESPONSE_LENGTH = 800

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
        search_kwargs={"k": 6, "score_threshold": SCORE_THRESHOLD}
    )
except Exception as e:
    print(f"Erreur chargement vectorstore : {e}")
    vectorstore = None
    retriever = None

# === LLM ===
llm = Ollama(
    model="gemma2:9b",
    base_url="http://localhost:11434",
    num_predict=3000,
    temperature=0.2,
    top_p=0.9
)

# === Prompt optimisé ===
prompt = ChatPromptTemplate.from_template("""
Tu es un assistant spécialisé dans les événements culturels.

Voici les événements trouvés :

{context}

Question de l'utilisateur : {question}

Instructions :
- Réponds uniquement à partir des événements ci-dessus.
- Si l'utilisateur demande une liste, présente les événements clairement (titre, lieu, date).
- Si une date est précisée, mentionne-la.
- Si aucune date n'est indiquée, écris "date non précisée".
- Sois clair, structuré et concis.
- Si aucun événement ne correspond, réponds simplement : "Je n'ai pas trouvé d'événement correspondant."
""")



def format_date(date_str: str) -> str:
    """Formate une date ISO en format lisible."""
    if not date_str or str(date_str).strip().lower() in ["", "nan", "none", "null"]:
        return "non précisée"
    try:
        # Nettoie le Z et les formats ISO
        date_str = str(date_str).replace("Z", "+00:00").strip()
        dt = datetime.fromisoformat(date_str)
        return dt.strftime("%d/%m/%Y à %Hh%M")
    except Exception:
        return str(date_str)


def format_docs(docs):
    """Formate les documents avec titre, lieu, date, etc."""
    if not docs:
        return "Aucun événement trouvé."

    formatted = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        titre = meta.get("titre", "Sans titre")
        ville = meta.get("ville", "")
        lieu = meta.get("lieu", "")
        date_brute = meta.get("date", "")

        # Formatage de la date
        date_formatee = format_date(date_brute)
        date_info = f"Date : {date_formatee}"

        bloc = f"[{i}] {titre}"
        if ville:
            bloc += f" ({ville})"
        if lieu:
            bloc += f"\n   Lieu : {lieu}"
        bloc += f"\n   {date_info}"
        bloc += f"\n   Extrait : {doc.page_content[:280].strip()}..."

        formatted.append(bloc)

    return "\n\n".join(formatted)
# === Chaîne RAG ===
def get_rag_chain():
    if retriever is None:
        return None
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

rag_chain = get_rag_chain()

# === Messages simples ===
SIMPLE_PATTERNS = [
    r"^(bonjour|Bonjour|salut|hello|Hello|hey|coucou|Coucou)\b",
    r"^(merci|Merci|thank|thanks)\b",
    r"^(ok|okay|d'accord|dac)\b",
    r"^(au revoir|bye|ciao)\b",
    r"^(ça va|comment vas)\b",
    r"^(test|Test)\b",
    

]

def est_message_simple(texte: str):
    texte = texte.lower().strip()
    for pattern in SIMPLE_PATTERNS:
        if re.search(pattern, texte):
            if "bonjour" in texte or "salut" in texte or "hello" in texte:
                return True, "Bonjour ! Comment puis-je vous aider pour les événements culturels ?"
            if "merci" in texte:
                return True, "Avec plaisir !"
            if "au revoir" in texte or "bye" in texte:
                return True, "Au revoir !"
            return True, "D'accord !"
    return False, None

def clean_response(texte: str) -> str:
    if not texte or not texte.strip():
        return "Je n'ai pas trouvé d'événement correspondant."

    # Nettoyage des préfixes classiques
    texte = re.sub(r"(?i)(system:|réponse\s*:|answer\s*:)", "", texte).strip()

    # Supprime les ** (Markdown)
    texte = re.sub(r"\*\*", "", texte)

    # Nettoie les sauts de ligne multiples
    texte = re.sub(r"\n\s*\n", "\n", texte)

    if len(texte) > MAX_RESPONSE_LENGTH:
        texte = texte[:MAX_RESPONSE_LENGTH].rsplit(" ", 1)[0] + "..."

    return texte

# === Logs de recherche ===
def build_search_logs(question: str, docs):
    logs = [
        f"Question : {question}",
        f"Seuil de score : {SCORE_THRESHOLD}",
        f"Documents trouvés : {len(docs)}"
    ]
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        titre = meta.get("titre", "?")[:50]
        ville = meta.get("ville", "")
        score = getattr(doc, "score", None)
        score_str = f" — score: {score:.3f}" if score else ""
        logs.append(f"[{i}] {titre} ({ville}){score_str}")
        logs.append(f"    → {doc.page_content[:120].replace(chr(10), ' ')}...")
    return logs

# === Modèles ===
class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    question: str
    reponse: str
    logs: list[str] = []

# === Endpoint principal ===


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide")

    question = request.question.strip()

    # Messages simples → pas de recherche
    est_simple, reponse_simple = est_message_simple(question)
    if est_simple:
        return AnswerResponse(
            question=question,
            reponse=reponse_simple,
            logs=["Message simple détecté — pas de recherche."]
        )

    if rag_chain is None or retriever is None:
        return AnswerResponse(
            question=question,
            reponse="Je n'ai pas trouvé d'événement correspondant.",
            logs=["Retriever non disponible."]
        )

    try:
        docs = retriever.invoke(question)
        search_logs = build_search_logs(question, docs)

        raw_response = rag_chain.invoke(question)
        reponse = clean_response(raw_response)
    except Exception as e:
        print(f"Erreur RAG : {e}")
        reponse = "Je n'ai pas trouvé d'événement correspondant."
        search_logs = [f"Erreur pendant la recherche : {str(e)}"]

    return AnswerResponse(question=question, reponse=reponse, logs=search_logs)

# === Endpoints de debug ===


@app.get("/debug/{question}")
def debug_retrieval(question: str):
    if retriever is None:
        return {"error": "Retriever non disponible"}
    docs = retriever.invoke(question)
    return {
        "question": question,
        "nb_docs_trouves": len(docs),
        "docs": [
            {
                "titre": d.metadata.get("titre"),
                "ville": d.metadata.get("ville"),
                "date": d.metadata.get("date"),
                "extrait": d.page_content[:200]
            }
            for d in docs
        ]
    }

@app.get("/debug-raw/{question}")
def debug_raw(question: str):
    if rag_chain is None:
        return {"error": "Chaîne non disponible"}
    raw = rag_chain.invoke(question)
    return {
        "reponse_brute": raw,
        "reponse_nettoyee": clean_response(raw)
    }

# === Rebuild ===
@app.post("/rebuild")
def rebuild(background_tasks: BackgroundTasks, x_api_key: str = Header(None)):
    if x_api_key != REBUILD_API_KEY:
        raise HTTPException(status_code=403, detail="Clé API invalide")

    with status_lock:
        if rebuild_status["running"]:
            return {"message": "Rebuild déjà en cours"}
        rebuild_status["running"] = True
        rebuild_status["progress"] = 0
        rebuild_status["message"] = "Démarrage..."
        rebuild_status["error"] = None

    def do_rebuild():
        try:
            def progress(p, m):
                with status_lock:
                    rebuild_status["progress"] = p
                    rebuild_status["message"] = m

            rebuild_index(
                json_path="./data/events.json",
                index_path="./vector_db/faiss_index",
                progress_callback=progress
            )
            with status_lock:
                rebuild_status["message"] = "Terminé"
                rebuild_status["progress"] = 100
        except Exception as e:
            with status_lock:
                rebuild_status["error"] = str(e)
                rebuild_status["message"] = "Erreur"
        finally:
            with status_lock:
                rebuild_status["running"] = False

    background_tasks.add_task(do_rebuild)
    return {"message": "Rebuild lancé"}

@app.get("/rebuild/status")
def rebuild_status_endpoint():
    with status_lock:
        return rebuild_status.copy()

    # Ajout de la route health
@app.get("/health")
def health_check():
    """Vérifie l'état de l'API et de ses dépendances."""
    status = {
        "status": "ok",
        "api": "running",
        "vectorstore": vectorstore is not None,
        "retriever": retriever is not None,
        "rag_chain": rag_chain is not None,
    }
    
    # Vérifie la connexion à Ollama
    try:
        import requests
        resp = requests.get("http://localhost:11434/api/tags", timeout=5)
        status["ollama"] = resp.status_code == 200
    except Exception:
        status["ollama"] = False
    
    # Nombre de documents si vectorstore disponible
    if vectorstore is not None:
        try:
            status["nb_documents"] = vectorstore.index.ntotal
        except Exception:
            status["nb_documents"] = "inconnu"
    
    # Statut global
    if not status["vectorstore"] or not status["ollama"]:
        status["status"] = "degraded"
    
    return status
# === Frontend ===
@app.get("/")
def serve_frontend():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend non trouvé"}

print("API prête.")