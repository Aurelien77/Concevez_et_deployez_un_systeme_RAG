import sys
from pathlib import Path
import os

api_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(api_root))

TEST_SET_PATH = Path(__file__).parent.parent.parent / "data" / "test_set.json"
import pytest
from fastapi.testclient import TestClient

import json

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

    long_text = "mot " * 200
    result = clean_response(long_text)
    assert len(result) <= 800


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


def test_ask_question_normale():
    """Test réel avec Ollama et FAISS."""
    response = client.post("/ask", json={"question": "concerts de jazz"})
    assert response.status_code == 200
    data = response.json()
    assert "reponse" in data
    assert len(data["reponse"]) > 0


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


def test_debug_retrieval():
    """Test réel du debug retrieval."""
    response = client.get("/debug/concert jazz")
    assert response.status_code == 200
    data = response.json()
    assert "nb_docs_trouves" in data


# === Tests automatisés – jeu de tests annotés ===

def load_annotated_tests():
    if not TEST_SET_PATH.exists():
        print(f"⚠️  Fichier de test non trouvé : {TEST_SET_PATH}")
        return []
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        data = json.load(f)
        print(f"✅ {len(data)} tests annotés chargés depuis {TEST_SET_PATH}")
        return data


@pytest.mark.parametrize("test_case", load_annotated_tests(), ids=lambda t: t.get("id", "no-id"))
def test_annotated_set(test_case):
    """Compare les réponses au jeu de test annoté (appels réels)."""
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