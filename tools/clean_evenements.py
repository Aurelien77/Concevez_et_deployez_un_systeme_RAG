#!/usr/bin/env python3
"""
Nettoie le fichier evenements_preprocessed.json :
- Supprime les balises HTML dans texte_pour_embedding
- Supprime les line terminators inhabituels (U+2028, U+2029)
- Normalise les espaces
"""

import json
import re
import html
from pathlib import Path

INPUT_FILE = "../data/evenements_preprocessed.json"
OUTPUT_FILE = "../data/evenements_clean.json"

def clean_html(text: str) -> str:
    if not text:
        return ""
    # Décoder les entités HTML (& → &, &nbsp; → espace, etc.)
    text = html.unescape(text)
    # Supprimer les balises HTML
    text = re.sub(r"<[^>]+>", " ", text)
    # Supprimer les line separators inhabituels
    text = text.replace("\u2028", " ").replace("\u2029", " ")
    # Normaliser les espaces et sauts de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()

def main():
    print(f"Lecture de {INPUT_FILE}...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"{len(data)} événements trouvés. Nettoyage en cours...")

    cleaned = 0
    for event in data:
        if "texte_pour_embedding" in event:
            original = event["texte_pour_embedding"]
            event["texte_pour_embedding"] = clean_html(original)
            if original != event["texte_pour_embedding"]:
                cleaned += 1

    print(f"{cleaned} textes nettoyés.")

    print(f"Sauvegarde dans {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("Terminé.")

if __name__ == "__main__":
    main()
