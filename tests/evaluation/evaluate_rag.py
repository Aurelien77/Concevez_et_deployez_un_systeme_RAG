import json
from modulefinder import test
import sys
from pathlib import Path
from urllib import response

# Ajoute la racine du projet au path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Import correct (adapte selon où se trouve réellement rag_chain)
from backend.main import rag_chain

def evaluate():
    test_set_path = project_root / "data" / "test_set.json"
    
    with open(test_set_path, encoding="utf-8") as f:
        tests = json.load(f)

    results = []
    for test in tests:
        if test.get("is_simple_message"):
            continue
        
        try:
            response = rag_chain.invoke(test["question"])
        except Exception as e:
            response = f"ERREUR: {str(e)}"
        
        # Dans evaluate_rag.py
        score = sum(1 for kw in test.get("reponse_attendue_contient", []) if kw.lower() in response.lower())
        coverage = score / max(len(test.get("reponse_attendue_contient", [])), 1)
        
        results.append({
            "question": test["question"],
            "response": response,
            "coverage": round(coverage, 2)
        })

    if results:
        avg_coverage = sum(r["coverage"] for r in results) / len(results)
        print(f"Couverture moyenne : {avg_coverage:.2%}")
    else:
        print("Aucun test à évaluer.")

    results_path = Path(__file__).parent / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"Résultats sauvegardés dans {results_path}")

if __name__ == "__main__":
    evaluate()