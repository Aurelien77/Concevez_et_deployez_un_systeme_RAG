import sys
from pathlib import Path

api_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(api_root))

# Ajoute la racine du projet (/app) au path pour trouver le module backend
project_root = Path("/app")
sys.path.insert(0, str(project_root))

import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

# Chemin vers le jeu de test (adapte si besoin)
TEST_SET_PATH = project_root / "data" / "test_set.json"

def load_annotated_tests():
    if not TEST_SET_PATH.exists():
        print(f"⚠️ Fichier non trouvé : {TEST_SET_PATH}")
        return []
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        data = json.load(f)
        print(f"✅ {len(data)} tests annotés chargés")
        return data

@pytest.mark.parametrize(
    "test_case",
    load_annotated_tests(),
    ids=lambda t: t.get("id", "no-id")
)
def test_annotated_set(test_case):
    """Compare les réponses du RAG au jeu de test annoté."""
    question = test_case["question"]
    expected_status = test_case.get("status_code", 200)

    response = client.post("/ask", json={"question": question})
    assert response.status_code == expected_status

    if expected_status != 200:
        return

    data = response.json()
    reponse = data.get("reponse", "").lower()

    # Vérifie les mots-clés attendus
    if "reponse_attendue_contient" in test_case:
        for mot in test_case["reponse_attendue_contient"]:
            assert mot.lower() in reponse, (
                f"Mot '{mot}' absent dans la réponse : {reponse}"
            )

    # Vérifie une réponse exacte si définie
    if "reponse_attendue_exacte" in test_case:
        assert reponse.strip() == test_case["reponse_attendue_exacte"].lower().strip()