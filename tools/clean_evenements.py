#!/usr/bin/env python3
"""
Nettoie le fichier evenements_preprocessed.json :
- Supprime les balises HTML dans texte_pour_embedding
- Supprime les line terminators inhabituels (U+2028, U+2029)
- Normalise les espaces
- Regroupe les doublons et les séances d'un même événement
"""

import json
import re
import html
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / ".." / "data"
INPUT_FILE = DATA_DIR / "evenements_preprocessed.json"
OUTPUT_FILE = DATA_DIR / "evenements_clean.json"
DATE_KEY = "Première date - Début"
GROUP_KEYS = ("Titre", "Ville", "Nom du lieu", "texte_pour_embedding")


def clean_html(text: str) -> str:
    if not text:
        return ""
    # Décoder les entités HTML (&amp; → &, &nbsp; → espace, etc.)
    text = html.unescape(text)
    # Supprimer les balises HTML
    text = re.sub(r"<[^>]+>", " ", text)
    # Supprimer les line separators inhabituels
    text = text.replace("\u2028", " ").replace("\u2029", " ")
    # Normaliser les espaces et sauts de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def group_events(data: list) -> list:
    """Garde une seule ligne par événement et rassemble ses dates."""
    groups = {}
    for event in data:
        key = tuple(event.get(k) for k in GROUP_KEYS)
        if key not in groups:
            groups[key] = (event, set())
        if event.get(DATE_KEY):
            groups[key][1].add(event[DATE_KEY])

    # Les dates sont au format ISO : l'ordre alphabétique est chronologique
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    result = []
    for event, dates in groups.values():
        dates = sorted(dates)
        if dates:
            upcoming = [d for d in dates if d >= now]
            # Prochaine séance, sinon la dernière passée
            event[DATE_KEY] = upcoming[0] if upcoming else dates[-1]
        event["Toutes les dates"] = dates
        result.append(event)
    return result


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

    total = len(data)
    data = group_events(data)
    print(f"{total - len(data)} doublons ou séances regroupés, {len(data)} événements conservés.")

    print(f"Sauvegarde dans {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("Terminé.")


if __name__ == "__main__":
    main()