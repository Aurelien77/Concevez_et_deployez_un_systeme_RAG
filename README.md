# Assistant RAG – Puls-Events

Système de recommandation d’événements culturels basé sur un **RAG** (Retrieval-Augmented Generation).  
L’assistant répond à des questions en français en s’appuyant sur des données Open Agenda indexées dans FAISS.

**Projet n°9** – Parcours Data Scientist Machine Learning – OpenClassrooms

---

## Objectif

Créer un assistant intelligent capable de :

- Répondre à des questions sur les événements culturels à venir
- Citer des événements pertinents (titre, lieu, date, ville…)
- Indiquer clairement quand aucun événement correspondant n’est trouvé
- Afficher les logs de recherche (documents retrouvés + scores)

---

## Structure du projet

```
├── backend/
│   ├── main.py              # API FastAPI + chaîne RAG
│   └── rag_engine.py        # Chargement / rebuild de l’index FAISS
├── frontend/
│   ├── index.html           # Interface de chat
│   ├── style.css
│   └── app.js
├── data/                    # Données sources (JSON prétraité)
├── vector_db/
│   └── faiss_index/         # Index FAISS (~150 000 documents)
├── tests/
│   ├── unit/                # Tests unitaires
│   └── test_annotated.py    # Tests sur jeu de test annoté
├── docker-compose.yml
├── dockerfile
├── requirements.txt
└── README.md
```

---

## Technologies

| Composant              | Technologie                     | Rôle                          |
|------------------------|---------------------------------|-------------------------------|
| API                    | FastAPI + Uvicorn               | Exposition du système         |
| Orchestration RAG      | LangChain                       | Chaîne retrieval + génération |
| Base vectorielle       | FAISS (faiss-cpu)               | Recherche de similarité       |
| Embeddings             | Mistral Embed (`mistral-embed`) | Vectorisation des documents   |
| LLM                    | Ollama – `gemma2:9b`            | Génération de la réponse      |
| Frontend               | HTML / CSS / JS                 | Interface de chat             |
| Conteneurisation       | Docker + Docker Compose         | Déploiement API + Ollama      |

---

## Installation & Lancement

### Option 1 – Avec Docker (recommandé)

```bash
# Cloner le repo
git clone https://github.com/Aurelien77/Concevez_et_deployez_un_systeme_RAG.git
cd Concevez_et_deployez_un_systeme_RAG

# Lancer API + Ollama
docker compose up --build
```

- **API** : http://localhost:8000
- **Interface** : http://localhost:8000
- **Swagger** : http://localhost:8000/docs
- **Ollama** : http://localhost:11434

### Option 2 – En local (sans Docker)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt

# Lancer Ollama séparément et puller le modèle
ollama pull gemma2:9b

# Lancer l’API
uvicorn backend.main:app --reload
```

---

## Endpoints principaux

| Méthode | Endpoint                   | Description                              |
|---------|----------------------------|------------------------------------------|
| `POST`  | `/ask`                     | Pose une question au RAG                 |
| `GET`   | `/debug/{question}`        | Documents retrouvés + scores             |
| `GET`   | `/debug-raw/{question}`    | Réponse brute du LLM                     |
| `POST`  | `/rebuild`                 | Relance la construction de l’index       |
| `GET`   | `/rebuild/status`          | Statut du rebuild                        |
| `GET`   | `/metadata`                | Métadonnées du système (modèles, seuil…) |
| `GET`   | `/`                        | Interface frontend                       |

Exemple de requête :

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quels concerts de jazz prochainement ?"}'
```

---

## Jeu de test annoté & Tests

- **Tests unitaires** : `tests/unit/`
- **Tests annotés** : `tests/test_annotated.py` + jeu de test (questions + réponses attendues)

Lancer les tests :

```bash
pytest tests/ -v

# ou uniquement les tests annotés
pytest tests/ -k "annotated" -v
```

---

## Configuration importante

| Paramètre              | Valeur actuelle     | Rôle                              |
|------------------------|---------------------|-----------------------------------|
| `SCORE_THRESHOLD`      | `0.1`               | Seuil de score de similarité      |
| LLM                    | `gemma2:9b`         | Modèle de génération              |
| Embeddings             | `mistral-embed`     | Embeddings Mistral                |
| `MAX_RESPONSE_LENGTH`  | `350`               | Longueur max de la réponse        |


---

## Notes

- L’index FAISS (~150 000 documents) est versionné dans `vector_db/`.
- Ne jamais committer de clés API (`.env`).
- Le rebuild de l’index se fait via l’endpoint `/rebuild` (clé API requise).

---

**Auteur** : Aurélien  
**Projet** : OpenClassrooms – Data Scientist – Projet 9
