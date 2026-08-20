"""Sortiert die Problem-Solver-Datensätze nach Klasse (grade).

Sortierreihenfolge: 3-4, 5-6, 7-8, 9-10, 11-12.
Liest jede JSONL-Datei, sortiert die Zeilen nach 'grade' (stabil: die
Reihenfolge innerhalb einer Klasse bleibt erhalten) und schreibt das
Ergebnis zurück in die Datei.
"""

import json
import sys
from pathlib import Path

GRADE_ORDER = ["3-4", "5-6", "7-8", "9-10", "11-12"]

BASE_DIR = Path(__file__).resolve().parent
FILES = [
    BASE_DIR / "Datasets" / "dataset_de.jsonl",
    BASE_DIR / "Datasets" / "dataset_en.jsonl",
]


def grade_index(row):
    """Sortierschlüssel: Position der Klasse in GRADE_ORDER."""
    grade = row.get("grade", "")
    try:
        return GRADE_ORDER.index(grade)
    except ValueError:
        return len(GRADE_ORDER)  # unbekannte Klassen ans Ende


def sort_file(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"WARNUNG: unlesbare Zeile in {path.name}: {exc}", file=sys.stderr)

    rows.sort(key=grade_index)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Zusammenfassung pro Klasse
    counts = {}
    for row in rows:
        counts[row.get("grade", "?")] = counts.get(row.get("grade", "?"), 0) + 1
    print(f"{path.name}: {len(rows)} Zeilen sortiert")
    for grade in GRADE_ORDER:
        print(f"  {grade}: {counts.get(grade, 0)}")
    for grade in sorted(set(counts) - set(GRADE_ORDER)):
        print(f"  {grade}: {counts[grade]} (unbekannt)")


def main():
    for path in FILES:
        if path.exists():
            sort_file(path)
        else:
            print(f"SKIP (fehlt): {path}")


if __name__ == "__main__":
    main()
