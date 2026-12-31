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
END_KEY = "Dernière date - Fin"
HOURS_KEY = "Horaires détaillés"
GROUP_KEYS = ("Titre", "Ville", "Nom du lieu", "texte_pour_embedding")


def clean_html(text: str) -> str:
    if not text:
        return ""
    # Décoder les entités HTML (&amp; → &, &nbsp; → espace, etc.)
    text = html.unescape(text)
    # Garder les sauts de ligne des paragraphes et des listes
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6])>", "\n", text)
    # Supprimer les autres balises HTML
    text = re.sub(r"</?[a-zA-Z!][^>]*>", " ", text)
    # Normaliser les espaces (y compris insécables, U+2028 et U+2029)
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_hours(value) -> list:
    try:
        return json.loads(value) if value else []
    except (json.JSONDecodeError, TypeError):
        return []


def group_events(data: list) -> list:
    """Garde une seule ligne par événement et rassemble ses dates."""
    groups = {}
    for event in data:
        key = tuple(event.get(k) for k in GROUP_KEYS)
        groups.setdefault(key, []).append(event)

    # Les dates sont au format ISO : l'ordre alphabétique est chronologique
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    result = []
    for events in groups.values():
        event = events[0]
        dates = sorted({e[DATE_KEY] for e in events if e.get(DATE_KEY)})
        if dates:
            upcoming = [d for d in dates if d >= now]
            # Prochaine séance, sinon la dernière passée
            event[DATE_KEY] = upcoming[0] if upcoming else dates[-1]
        event["Toutes les dates"] = dates

        ends = [e[END_KEY] for e in events if e.get(END_KEY)]
        if ends:
            event[END_KEY] = max(ends)

        # Réunir les horaires de toutes les lignes du groupe
        hours = {(h.get("begin"), h.get("end")): h
                 for e in events for h in parse_hours(e.get(HOURS_KEY))}
        if hours:
            ordered = sorted(hours.values(), key=lambda h: h.get("begin") or "")
            event[HOURS_KEY] = json.dumps(ordered, ensure_ascii=False)
        result.append(event)
    return result


def main():
    print(f"Lecture de {INPUT_FILE}...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"{len(data)} événements trouvés. Nettoyage en cours...")

    cleaned = 0
    for event in data:
        # Nettoyer aussi la description du lieu
        for key in ("texte_pour_embedding", "Description du lieu"):
            original = event.get(key)
            if original:
                event[key] = clean_html(original)
                if key == "texte_pour_embedding" and original != event[key]:
                    cleaned += 1

    print(f"{cleaned} textes nettoyés.")

    total = len(data)
    data = group_events(data)
    print(f"{total - len(data)} doublons ou séances regroupés, {len(data)} événements conservés.")

    print(f"Sauvegarde dans {OUTPUT_FILE}...")
    # U+2028 / U+2029 : retirés de tous les champs
    content = json.dumps(data, ensure_ascii=False, indent=2)
    content = content.replace("\u2028", " ").replace("\u2029", " ")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(content)

    print("Terminé.")


if __name__ == "__main__":
    main()