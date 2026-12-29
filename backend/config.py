import os
from dotenv import load_dotenv

# Charger le .env 
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# === LLM ===
LLM_MODEL = "gemma2:9b"
LLM_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_TEMPERATURE = 0.2
LLM_TOP_P = 0.9
LLM_NUM_PREDICT = 3000

# === Embeddings ===
EMBEDDING_MODEL = "mistral-embed"

# === RAG ===
SCORE_THRESHOLD = 0.2
K_RESULTS = 6
MAX_RESPONSE_LENGTH = 800

# === API ===
REBUILD_API_KEY = os.getenv("REBUILD_API_KEY")
if not REBUILD_API_KEY:
    raise ValueError("REBUILD_API_KEY manquante dans le fichier .env")

# === Chemins ===
INDEX_PATH = "./vector_db/faiss_index"
DATA_PATH = "./data/events.json"


# === Prompt ===
PROMPT_TEMPLATE = """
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
"""