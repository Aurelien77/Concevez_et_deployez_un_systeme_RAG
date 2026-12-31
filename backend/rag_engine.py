import os
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS
from typing import Callable, Optional
from backend.config import EMBEDDING_MODEL

# Charger le .env depuis le dossier backend
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

def rebuild_index(
    json_path: str = "data/evenements_clean.json",
    index_path: str = "vector_db/faiss_index",
    progress_callback: Optional[Callable[[int, str], None]] = None,
    batch_size: int = 100
):
    def update(progress: int, message: str):
        if progress_callback:
            progress_callback(progress, message)
        print(f"[{progress}%] {message}")

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("Clé API Mistral manquante dans le fichier .env")

    update(5, "Chargement des données...")
    # Les valeurs manquantes deviennent "" au lieu de NaN
    df = pd.read_json(json_path).fillna("")
    # On écarte les événements sans texte à vectoriser
    df = df[df["texte_pour_embedding"].str.strip() != ""]
    if df.empty:
        raise ValueError("Aucun événement à indexer")
    update(10, f"{len(df)} événements chargés")

    documents = [
        Document(
            page_content=row["texte_pour_embedding"],
            metadata={
                "id": int(i),
                "titre": row.get("Titre", ""),
                "ville": row.get("Ville", ""),
                "lieu": row.get("Nom du lieu", ""),
                "departement": row.get("Département", ""),
                "date": str(row.get("Première date - Début", "")),
                "date_fin": str(row.get("Dernière date - Fin", "")),
                "image": row.get("Image", ""),
                "credits_image": row.get("Crédits image", ""),
                "age_min": row.get("Age minimum", ""),
                "age_max": row.get("Age maximum", ""),
                "accessibilite": row.get("Accessibilité", ""),
                "inscription": row.get("Registration", ""),
                "site_web": row.get("Site web du lieu", ""),
                "telephone": row.get("Téléphone du lieu", ""),
            }
        )
        for i, row in df.iterrows()
    ]

    update(15, "Découpage en chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    total_chunks = len(chunks)
    update(20, f"{total_chunks} chunks créés")

    update(25, "Chargement du modèle d'embedding Mistral...")
    embeddings = MistralAIEmbeddings(
        model=EMBEDDING_MODEL,
        mistral_api_key=api_key
    )

    update(30, "Début de la vectorisation...")
    vectorstore = None
    num_batches = (total_chunks + batch_size - 1) // batch_size

    for i in range(0, total_chunks, batch_size):
        batch = chunks[i:i + batch_size]
        batch_num = i // batch_size + 1

        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embeddings)
        else:
            vectorstore.add_documents(batch)

        progress = 30 + int(60 * batch_num / num_batches)
        update(progress, f"Vectorisation : {batch_num}/{num_batches} lots ({i + len(batch)}/{total_chunks} chunks)")

    update(95, "Sauvegarde de l'index...")
    vectorstore.save_local(index_path)
    update(100, "Index reconstruit avec succès")

    return vectorstore


def load_vectorstore(index_path: str = "vector_db/faiss_index"):
    api_key = os.getenv("MISTRAL_API_KEY")
    embeddings = MistralAIEmbeddings(
        model=EMBEDDING_MODEL,
        mistral_api_key=api_key
    )
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )