import os
from dotenv import load_dotenv

# Charger le .env 
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# === LLM ===
LLM_MODEL = "gemma2:2b"
LLM_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_TEMPERATURE = 0.2
LLM_TOP_P = 0.9
LLM_NUM_PREDICT = 300
LLM_NUM_CTX = 4096

# === Embeddings ===
EMBEDDING_MODEL = "mistral-embed"

# === RAG ===
SCORE_THRESHOLD = 0.2
K_RESULTS = 3
MAX_RESPONSE_LENGTH = 800

# === API ===
REBUILD_API_KEY = os.getenv("REBUILD_API_KEY")
if not REBUILD_API_KEY:
    raise ValueError("REBUILD_API_KEY manquante dans le fichier .env")

# Routes /debug actives seulement si DEBUG=true dans le .env
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# === Chemins ===
INDEX_PATH = "./vector_db/faiss_index"
DATA_PATH = "./data/evenements_clean.json"


# === Prompt ===
PROMPT_TEMPLATE = """
Tu es un assistant spécialisé dans les événements culturels.

Voici les événements trouvés :

{context}

Question de l'utilisateur : {question}

Instructions :
- Réponds uniquement à partir des événements ci-dessus.
- Présente chaque événement une seule fois, exactement sous cette forme, avec une ligne vide entre deux événements :
• Titre (Ville)
  Lieu : ...
  Date : ...
- Utilise le titre, la ville, le lieu et la date indiqués en tête de chaque événement.
- N'ajoute les programmes détaillés que si la question le demande explicitement
- N'ajoute pas d'autres dates, ni d'astérisques.
- Les images sont affichées automatiquement : n'en parle pas.
- Sois clair, structuré et concis : moins de 800 caractères.
- Si aucun événement ne correspond, réponds simplement : "Je n'ai pas trouvé d'événement correspondant."
- Ne présente chaque événement qu'une seule fois, sans les numéros [1], [2] ni le mot « Extrait ».
"""