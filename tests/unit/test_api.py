import sys
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
import backend.main as main

api_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(api_root))

import pytest
from fastapi.testclient import TestClient

from backend.main import app, est_message_simple, clean_response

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




def test_ask_avec_faux_rag(monkeypatch):
    doc = Document(page_content="Atelier jazz", metadata={"titre": "Zoot"})
    monkeypatch.setattr(main, "retriever", RunnableLambda(lambda q: [doc]))
    monkeypatch.setattr(main, "generation_chain", RunnableLambda(lambda x: "Atelier Zoot"))
    data = client.post("/ask", json={"question": "jazz"}).json()
    assert data["reponse"] == "Atelier Zoot"


def test_troncature():
    resultat = clean_response("mot " * 300)
    assert resultat.endswith("...")
    assert len(resultat) <= main.MAX_RESPONSE_LENGTH + 3