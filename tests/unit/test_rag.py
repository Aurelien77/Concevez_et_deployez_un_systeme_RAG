import sys
from pathlib import Path
import json
from datetime import datetime

api_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(api_root))

TEST_SET_PATH = Path(__file__).parent.parent.parent / "data" / "test_set.json"
RESULTS_PATH = Path(__file__).parent / "results.json"

import pytest
pytestmark = pytest.mark.integration
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

# Stockage des résultats pour le rapport final
all_results = []


def test_ask_question_normale():
    """Test réel avec Ollama et FAISS."""
    response = client.post("/ask", json={"question": "concerts de jazz"})
    assert response.status_code == 200
    data = response.json()
    assert "reponse" in data
    assert len(data["reponse"]) > 0


def test_debug_retrieval():
    """Test réel du debug retrieval."""
    response = client.get("/debug/concert jazz")
    assert response.status_code == 200
    data = response.json()
    assert "nb_docs_trouves" in data


def load_annotated_tests():
    if not TEST_SET_PATH.exists():
        print(f"⚠️  Fichier de test non trouvé : {TEST_SET_PATH}")
        return []
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        data = json.load(f)
        print(f"✅ {len(data)} tests annotés chargés depuis {TEST_SET_PATH}")
        return data


def calculate_coverage(reponse: str, keywords: list) -> float:
    """Calcule le score de couverture."""
    if not keywords:
        return 1.0
    found = sum(1 for kw in keywords if kw.lower() in reponse.lower())
    return found / len(keywords)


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

    # Calcul du score de couverture
    keywords = test_case.get("reponse_attendue_contient", [])
    coverage = calculate_coverage(reponse, keywords)
    
    # Stockage du résultat
    result = {
        "id": test_case.get("id", "unknown"),
        "question": question,
        "response": reponse[:200],
        "keywords_expected": keywords,
        "keywords_found": [kw for kw in keywords if kw.lower() in reponse],
        "coverage": round(coverage, 2),
        "passed": coverage == 1.0
    }
    all_results.append(result)
    
    # Affichage pour le CI
    status = "✅" if coverage == 1.0 else "❌"
    print(f"\n{status} [{test_case.get('id')}] Couverture: {coverage:.0%}")
    print(f"   Mots-clés trouvés: {result['keywords_found']}")
    
    # Assertions
    if "reponse_attendue_contient" in test_case:
        for mot in test_case["reponse_attendue_contient"]:
            assert mot.lower() in reponse, f"Mot '{mot}' absent dans : {reponse}"

    if "reponse_attendue_exacte" in test_case:
        assert reponse.strip() == test_case["reponse_attendue_exacte"].lower().strip()


def test_generate_report():
    """Génère le rapport de couverture (à lancer en dernier)."""
    if not all_results:
        pytest.skip("Aucun résultat à rapporter")
    
    avg_coverage = sum(r["coverage"] for r in all_results) / len(all_results)
    passed = sum(1 for r in all_results if r["passed"])
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_tests": len(all_results),
        "passed": passed,
        "failed": len(all_results) - passed,
        "average_coverage": round(avg_coverage, 2),
        "results": all_results
    }
    
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # Affichage pour le CI
    print("\n" + "=" * 50)
    print("📊 RAPPORT DE COUVERTURE RAG")
    print("=" * 50)
    print(f"Tests passés    : {passed}/{len(all_results)}")
    print(f"Couverture moy. : {avg_coverage:.0%}")
    print(f"Rapport         : {RESULTS_PATH}")
    print("=" * 50)
    
    # Assertion sur la couverture moyenne
    assert avg_coverage >= 0.7, f"Couverture trop faible : {avg_coverage:.0%}"