from fastapi import FastAPI, Header, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from backend.rag_engine import load_vectorstore, rebuild_index
from datetime import datetime
from backend.modeles import QuestionRequest, AnswerResponse
import requests
import threading
import os
import re

from backend.config import (
    LLM_MODEL,
    LLM_BASE_URL,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    LLM_NUM_PREDICT,
    LLM_NUM_CTX,
    EMBEDDING_MODEL,
    SCORE_THRESHOLD,
    K_RESULTS,
    MAX_RESPONSE_LENGTH,
    REBUILD_API_KEY,
    DEBUG,
    INDEX_PATH,
    DATA_PATH,
    PROMPT_TEMPLATE,
)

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
    vectorstore = load_vectorstore(index_path=INDEX_PATH)
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": K_RESULTS, "score_threshold": SCORE_THRESHOLD}
    )
except Exception as e:
    print(f"Erreur chargement vectorstore : {e}")
    vectorstore = None
    retriever = None

# === LLM ===
llm = Ollama(
    model=LLM_MODEL,
    base_url=LLM_BASE_URL,
    num_predict=LLM_NUM_PREDICT,
    num_ctx=LLM_NUM_CTX,
    temperature=LLM_TEMPERATURE,
    top_p=LLM_TOP_P
)

# === Prompt ===
prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

# === Formatage ===
def format_date(date_str: str) -> str:
    """Formate une date ISO en format lisible."""
    if not date_str or str(date_str).strip().lower() in ["", "nan", "none", "null"]:
        return "non précisée"
    try:
        date_str = str(date_str).replace("Z", "+00:00").strip()
        dt = datetime.fromisoformat(date_str)
        return dt.strftime("%d/%m/%Y à %Hh%M")
    except Exception:
        return str(date_str)


def format_docs(docs):
    """
    Formate les documents récupérés par FAISS pour les envoyer au LLM.
    Extrait les métadonnées (titre, ville, lieu, date) et les structure
    en blocs de texte lisibles.
    """
    if not docs:
        return "Aucun événement trouvé."

    formatted = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        titre = meta.get("titre", "Sans titre")
        ville = meta.get("ville", "")
        lieu = meta.get("lieu", "")
        date_brute = meta.get("date", "")

        date_formatee = format_date(date_brute)
        date_info = f"Date : {date_formatee}"

        bloc = f"[{i}] {titre}"
        if ville:
            bloc += f" ({ville})"
        if lieu:
            bloc += f"\n   Lieu : {lieu}"
        bloc += f"\n   {date_info}"
        bloc += f"\n   Extrait : {doc.page_content.strip()}"

        formatted.append(bloc)

    return "\n\n".join(formatted)

# === Chaînes RAG ===
# Génération seule : le contexte est fourni par l'appelant
generation_chain = prompt | llm | StrOutputParser()

def get_rag_chain():
    """Chaîne complète (recherche + génération)."""
    if retriever is None:
        return None
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | generation_chain
    )

rag_chain = get_rag_chain()

# === Messages simples ===
SIMPLE_PATTERNS = [
    r"^(bonjour|salut|hello|hey|coucou)\b",
    r"^(merci|thank|thanks)\b",
    r"^(ok|okay|d'accord|dac)\b",
    r"^(au revoir|bye|ciao)\b",
    r"^(ça va|comment vas)\b",
    r"^(test)\b",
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

    texte = re.sub(r"(?i)(system:|réponse\s*:|answer\s*:)", "", texte).strip()
    texte = re.sub(r"\*\*", "", texte)
    texte = re.sub(r"\n\s*\n", "\n", texte)

    if len(texte) > MAX_RESPONSE_LENGTH:
        texte = texte[:MAX_RESPONSE_LENGTH].rsplit(" ", 1)[0] + "..."

    return texte

# === Logs de recherche ===
def build_search_logs(question: str, docs, context: str):
    """Logs détaillés du processus RAG."""
    logs = []
    
    logs.append("=" * 50)
    logs.append("QUESTION REÇUE")
    logs.append("=" * 50)
    logs.append(f"Question : {question}")
    logs.append(f"Longueur : {len(question)} caractères")
    logs.append("")
    
    logs.append("=" * 50)
    logs.append("RECHERCHE DANS FAISS")
    logs.append("=" * 50)
    logs.append(f"Index : {INDEX_PATH}")
    logs.append(f"Modèle embedding : {EMBEDDING_MODEL}")
    logs.append(f"Paramètre K : {K_RESULTS}")
    logs.append(f"Seuil de score : {SCORE_THRESHOLD}")
    logs.append(f"Documents trouvés : {len(docs)}")
    logs.append("")
    
    logs.append("=" * 50)
    logs.append("DOCUMENTS RÉCUPÉRÉS")
    logs.append("=" * 50)
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        titre = meta.get("titre", "?")[:40]
        ville = meta.get("ville", "")
        score = getattr(doc, "score", None)
        score_str = f" | score: {score:.3f}" if score else ""
        logs.append(f"[{i}] {titre} ({ville}){score_str}")
        logs.append(f"    Taille : {len(doc.page_content)} caractères")
    logs.append("")
    
    logs.append("=" * 50)
    logs.append("CONTEXTE GÉNÉRÉ")
    logs.append("=" * 50)
    logs.append(f"Taille du contexte : {len(context)} caractères")
    logs.append(f"Nombre de tokens estimé : ~{len(context) // 4}")
    logs.append("")
    
    logs.append("=" * 50)
    logs.append("GÉNÉRATION LLM")
    logs.append("=" * 50)
    logs.append(f"Modèle : {LLM_MODEL}")
    logs.append(f"URL : {LLM_BASE_URL}")
    logs.append(f"Température : {LLM_TEMPERATURE}")
    logs.append(f"Max tokens : {LLM_NUM_PREDICT}")
    logs.append("")
    
    return logs

class AnswerWithImages(AnswerResponse):
    evenements: list[dict] = []

# === Endpoint principal ===
@app.post("/ask", response_model=AnswerWithImages)
def ask_question(request: QuestionRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide")

    question = request.question.strip()
    
    print("\n" + "=" * 60)
    print(f"NOUVELLE REQUÊTE : {question[:50]}...")
    print("=" * 60)

    est_simple, reponse_simple = est_message_simple(question)
    if est_simple:
        print("Message simple détecté — pas de recherche RAG")
        return AnswerResponse(
            question=question,
            reponse=reponse_simple,
            logs=["Message simple détecté — pas de recherche."]
        )

    if retriever is None:
        print("Retriever non disponible")
        raise HTTPException(status_code=503, detail="Recherche indisponible")

    try:
        print("Recherche dans FAISS...")
        docs = retriever.invoke(question)
        print(f"   → {len(docs)} documents trouvés")

        # Rien au-dessus du seuil : on n'appelle pas le LLM
        if not docs:
            return AnswerResponse(
                question=question,
                reponse="Je n'ai pas trouvé d'événement correspondant.",
                logs=["Aucun document au-dessus du seuil."]
            )
        
        print("Formatage du contexte...")
        context = format_docs(docs)
        print(f"   → Contexte : {len(context)} caractères")
        
        print(f"Génération avec {LLM_MODEL}...")
        raw_response = generation_chain.invoke(
            {"context": context, "question": question}
        )
        print(f"   → Réponse générée : {len(raw_response)} caractères")
        
        reponse = clean_response(raw_response)
        print(f"Réponse finale : {len(reponse)} caractères")
        
        search_logs = build_search_logs(question, docs, context)
        
    except Exception as e:
        print(f"Erreur RAG : {e}")
        raise HTTPException(status_code=503, detail="Génération indisponible")

    print("=" * 60 + "\n")
    # Une seule vignette par événement, même s'il a plusieurs chunks
    evenements = {
        d.metadata.get("titre"): {
            "titre": d.metadata.get("titre"),
            "image": d.metadata.get("image", ""),
        }
        for d in docs
    }
    return AnswerWithImages(
        question=question, reponse=reponse, logs=search_logs,
        evenements=list(evenements.values()),
    )

# === Endpoints de debug ===
@app.get("/debug/{question}")
def debug_retrieval(question: str):
    if not DEBUG:
        raise HTTPException(status_code=404)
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
    if not DEBUG:
        raise HTTPException(status_code=404)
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
        global vectorstore, retriever, rag_chain
        try:
            def progress(p, m):
                with status_lock:
                    rebuild_status["progress"] = p
                    rebuild_status["message"] = m

            vectorstore = rebuild_index(
                json_path=DATA_PATH,
                index_path=INDEX_PATH,
                progress_callback=progress
            )
            # Recharge le nouvel index en mémoire sans redémarrer l'API
            retriever = vectorstore.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"k": K_RESULTS, "score_threshold": SCORE_THRESHOLD}
            )
            rag_chain = get_rag_chain()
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

# === Health ===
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
    
    try:
        resp = requests.get(f"{LLM_BASE_URL}/api/tags", timeout=5)
        status["ollama"] = resp.status_code == 200
    except Exception:
        status["ollama"] = False
    
    if vectorstore is not None:
        try:
            status["nb_documents"] = vectorstore.index.ntotal
        except Exception:
            status["nb_documents"] = "inconnu"
    
    if not status["vectorstore"] or not status["ollama"]:
        status["status"] = "degraded"
    
    return status

# === Metadata ===
@app.get("/metadata", tags=["Monitoring"])
def get_metadata():
    """Métadonnées techniques de l'API et de l'index."""
    nb_docs = 0
    if vectorstore is not None:
        try:
            nb_docs = vectorstore.index.ntotal
        except Exception:
            nb_docs = "inconnu"

    return {
        "api_version": "1.0",
        "modele_llm": LLM_MODEL,
        "modele_embedding": EMBEDDING_MODEL,
        "score_threshold": SCORE_THRESHOLD,
        "k": K_RESULTS,
        "nb_documents_indexes": nb_docs,
        "index_path": INDEX_PATH,
        "endpoints": ["/ask", "/rebuild", "/metadata", "/health"]
    }

# === Frontend ===
@app.get("/")
def serve_frontend():
    index_path = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend non trouvé"}

print("API prête.")