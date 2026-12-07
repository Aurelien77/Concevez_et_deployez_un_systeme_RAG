import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from typing import Callable, Optional

def rebuild_index(
    json_path: str = "data/evenements_preprocessed.json",
    index_path: str = "vector_db/faiss_index",
    progress_callback: Optional[Callable[[int, str], None]] = None,
    batch_size: int = 500
):
    """
    Reconstruit l'index FAISS avec suivi de progression.
    progress_callback(progress: int, message: str)
    """
    def update(progress: int, message: str):
        if progress_callback:
            progress_callback(progress, message)
        print(f"[{progress}%] {message}")

    update(5, "Chargement des données...")
    df = pd.read_json(json_path)
    update(10, f"{len(df)} événements chargés")

    documents = [
        Document(
            page_content=row["texte_pour_embedding"],
            metadata={
                "titre": row.get("Titre", ""),
                "ville": row.get("Ville", ""),
                "lieu": row.get("Nom du lieu", ""),
                "date": str(row.get("Première date - Début", ""))
            }
        )
        for _, row in df.iterrows()
    ]

    update(15, "Découpage en chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)
    total_chunks = len(chunks)
    update(20, f"{total_chunks} chunks créés")

    update(25, "Chargement du modèle d'embedding...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    # Création de l'index par lots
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

        # Progression de 30% à 90%
        progress = 30 + int(60 * batch_num / num_batches)
        update(progress, f"Vectorisation : {batch_num}/{num_batches} lots ({i + len(batch)}/{total_chunks} chunks)")

    update(95, "Sauvegarde de l'index...")
    vectorstore.save_local(index_path)
    update(100, "Index reconstruit avec succès")

    return vectorstore


def load_vectorstore(index_path: str = "vector_db/faiss_index"):
    """Charge un index FAISS existant."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )