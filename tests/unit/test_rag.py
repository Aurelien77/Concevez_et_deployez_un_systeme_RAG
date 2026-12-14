import sys
from pathlib import Path
import os

api_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(api_root))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

import json


# Mock AVANT l'import de main
with patch("backend.rag_engine.load_vectorstore", return_value=MagicMock()):
    from backend.main import app, est_message_simple, clean_response
    from backend.rag_engine import load_vectorstore, rebuild_index

client = TestClient(app)

# === Tests des fonctions utilitaires ===

def test_est_message_simple():
    est_simple, reponse = est_message_simple("bonjour")
    assert est_simple is True
    assert "Bonjour" in reponse

    est_simple, reponse = est_message_simple("merci beaucoup")
    assert est_simple is True

    est_simple, _ = est_message_simple("concerts de jazz à Paris")
    assert est_simple is False

    est_simple, reponse = est_message_simple("ok")
    assert est_simple is True


def test_clean_response():
    texte_sale = "System: blabla\nRéponse : Voici un concert intéressant."
    resultat = clean_response(texte_sale)
    assert "concert" in resultat.lower()
    assert "system" not in resultat.lower()

    assert "pas trouvé" in clean_response("ok").lower()

    long_text = "mot " * 200
    result = clean_response(long_text)
    assert len(result) <= 353


def test_clean_response_vide():
    assert clean_response("") == "Je n'ai pas trouvé d'événement correspondant."
    assert clean_response(None) == "Je n'ai pas trouvé d'événement correspondant."


# === Tests des endpoints ===

def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_ask_message_simple():
    response = client.post("/ask", json={"question": "bonjour"})
    assert response.status_code == 200
    data = response.json()
    assert "reponse" in data
    assert "Bonjour" in data["reponse"]


def test_ask_question_vide():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400


@patch("backend.main.get_rag_chain")
def test_ask_question_normale(mock_get_chain):
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "Il y a un concert de jazz à Paris le 15 décembre."
    mock_get_chain.return_value = mock_chain

    import backend.main as main_module
    main_module.rag_chain = mock_chain

    response = client.post("/ask", json={"question": "concerts de jazz"})
    assert response.status_code == 200
    data = response.json()
    assert "jazz" in data["reponse"].lower()


@patch("backend.main.get_rag_chain")
def test_ask_question_erreur(mock_get_chain):
    mock_chain = MagicMock()
    mock_chain.invoke.side_effect = Exception("Erreur simulée")
    mock_get_chain.return_value = mock_chain

    import backend.main as main_module
    main_module.rag_chain = mock_chain

    response = client.post("/ask", json={"question": "concerts de jazz"})
    assert response.status_code == 200
    data = response.json()
    assert "pas trouvé" in data["reponse"].lower()


def test_rebuild_status():
    response = client.get("/rebuild/status")
    assert response.status_code == 200
    data = response.json()
    assert "running" in data
    assert "progress" in data


def test_rebuild_sans_cle():
    response = client.post("/rebuild")
    assert response.status_code == 403


def test_rebuild_mauvaise_cle():
    response = client.post("/rebuild", headers={"x-api-key": "mauvaise"})
    assert response.status_code == 403


@patch("backend.main.rebuild_status", {"running": True, "progress": 50, "message": "En cours", "error": None})
def test_rebuild_deja_en_cours():
    response = client.post("/rebuild", headers={"x-api-key": "changeme"})
    assert response.status_code == 409


# === Tests de rag_engine ===

@patch("backend.rag_engine.FAISS.load_local")
@patch("backend.rag_engine.MistralAIEmbeddings")
def test_load_vectorstore(mock_embeddings, mock_load):
    mock_load.return_value = MagicMock()
    result = load_vectorstore()
    assert result is not None


@patch("backend.rag_engine.pd.read_json")
@patch("backend.rag_engine.MistralAIEmbeddings")
@patch("backend.rag_engine.FAISS.from_documents")
def test_rebuild_index(mock_from_documents, mock_embeddings, mock_read_json):
    mock_df = MagicMock()
    mock_df.iterrows.return_value = [
        (0, {"texte_pour_embedding": "Concert de jazz", "Titre": "Jazz", "Ville": "Paris"})
    ]
    mock_df.__len__.return_value = 1
    mock_read_json.return_value = mock_df

    mock_vectorstore = MagicMock()
    mock_from_documents.return_value = mock_vectorstore

    progress_calls = []
    def progress_callback(p, m):
        progress_calls.append((p, m))

    result = rebuild_index(
        json_path="fake.json",
        index_path="fake_index",
        progress_callback=progress_callback,
        batch_size=10
    )

    assert result is not None
    assert len(progress_calls) > 0
    mock_vectorstore.save_local.assert_called_once()


# === Tests des endpoints de debug ===

@patch("backend.main.retriever")
def test_debug_retrieval(mock_retriever):
    mock_doc = MagicMock()
    mock_doc.page_content = "Contenu du document"
    mock_doc.metadata = {"titre": "Test"}
    
    mock_retriever.invoke = MagicMock(return_value=[mock_doc])

    response = client.get("/debug/concert jazz")
    assert response.status_code == 200
    data = response.json()
    assert data["nb_docs_trouves"] == 1


@patch("backend.main.get_rag_chain")
def test_debug_raw(mock_get_chain):
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "Réponse brute du modèle"
    mock_get_chain.return_value = mock_chain

    import backend.main as main_module
    main_module.rag_chain = mock_chain

    response = client.get("/debug-raw/concert jazz")
    assert response.status_code == 200
    data = response.json()
    assert "reponse_brute" in data
    assert "reponse_nettoyee" in data


# === Tests automatisés – jeu de tests annotés ===

# Chemin corrigé : remonte de tests/unit/ vers la racine, puis data/
TEST_SET_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "test_set.json"

def load_annotated_tests():
    if not TEST_SET_PATH.exists():
        print(f"⚠️  Fichier de test non trouvé : {TEST_SET_PATH}")
        return []
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        data = json.load(f)
        print(f"✅ {len(data)} tests annotés chargés depuis {TEST_SET_PATH}")
        return data

@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true",
    reason="Tests annotés désactivés en CI (index FAISS non disponible)"
)
@pytest.mark.parametrize("test_case", load_annotated_tests(), ids=lambda t: t.get("id", "no-id"))
def test_annotated_set(test_case):
    """Compare les réponses au jeu de test annoté."""
    question = test_case["question"]
    expected_status = test_case.get("status_code", 200)

    response = client.post("/ask", json={"question": question})
    assert response.status_code == expected_status

    if expected_status != 200:
        return

    data = response.json()
    reponse = data.get("reponse", "").lower()

    if "reponse_attendue_contient" in test_case:
        for mot in test_case["reponse_attendue_contient"]:
            assert mot.lower() in reponse, f"Mot '{mot}' absent dans : {reponse}"

    if "reponse_attendue_exacte" in test_case:
        assert reponse.strip() == test_case["reponse_attendue_exacte"].lower().strip()
    """Compare les réponses au jeu de test annoté."""
    question = test_case["question"]
    expected_status = test_case.get("status_code", 200)

    response = client.post("/ask", json={"question": question})
    assert response.status_code == expected_status

    if expected_status != 200:
        return

    data = response.json()
    reponse = data.get("reponse", "").lower()

    if "reponse_attendue_contient" in test_case:
        for mot in test_case["reponse_attendue_contient"]:
            assert mot.lower() in reponse, f"Mot '{mot}' absent dans : {reponse}"

    if "reponse_attendue_exacte" in test_case:
        assert reponse.strip() == test_case["reponse_attendue_exacte"].lower().strip()