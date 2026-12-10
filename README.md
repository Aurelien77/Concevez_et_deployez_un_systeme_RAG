# Assistant RAG - Puls-Events

Système de recommandation d'événements culturels basé sur un RAG (Retrieval-Augmented Generation).

## Objectif

Créer un assistant intelligent capable de répondre à des questions sur les événements culturels à venir en s'appuyant sur des données Open Agenda.

## Structure du projet

```
├── API/                   # (à venir) API FastAPI
├── requirements.txt
├── .env                   # Clés API (non versionné)
└── README.md
```

## Installation

```bash
# Créer l'environnement
python -m venv .venv

# Activer
# Windows :
.venv\\Scripts\\activate
# Linux/macOS :
source .venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

## Utilisation

1. Placer le fichier CSV Open Agenda dans le dossier `data/`
2. Lancer le notebook de pré-processing pour créer l'index FAISS
3. L'index est sauvegardé dans `vector\_db/`

## Technologies

* **LangChain** : orchestration du RAG
* **FAISS** : base vectorielle
* **Sentence-Transformers** : embeddings locaux
* **Pandas** : pré-processing des données

## Notes

* Utiliser `faiss-cpu` pour la portabilité
* Ne jamais committer le fichier `.env`
* L'index FAISS peut être régénéré à partir des données

