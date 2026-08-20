# -*- coding: utf-8 -*-
"""Fügt die handgeschriebenen Erweiterungen (je +130 pro Klasse, DE+EN)
in beide Datasets ein und sortiert danach nach Klasse.

Aufruf: python Calc_LMs_problem_solver/Datasets/_build_ext.py
Neue Beispiele liegen in Calc_LMs_problem_solver/Datasets/_ext/
  data_<klasse>_<de|en>_<nr>.py, jede Datei definiert DATA=[{input,target}, ...]
"""
import json
import re
import sys
from pathlib import Path

BASE = Path("Calc_LMs_problem_solver") / "Datasets"
EXT_DIR = BASE / "_ext"
sys.path.insert(0, str(EXT_DIR))

PATTERN = re.compile(r"^data_(34|56|78|910|1112)_(de|en)_(\d+)\.py$")
GRADES = {"34": "3-4", "56": "5-6", "78": "7-8", "910": "9-10", "1112": "11-12"}

def collect():
    """Gibt {('34','de'): [items...], ...} in Dateinamen-Reihenfolge zurück."""
    cells = {}
    for f in sorted(EXT_DIR.glob("data_*.py")):
        m = PATTERN.match(f.name)
        if not m:
            continue
        grade, lang = m.group(1), m.group(2)
        ns = {}
        exec(f.read_text(encoding="utf-8"), ns)
        key = (grade, lang)
        cells.setdefault(key, []).extend(ns.get("DATA", []))
    return cells

def main():
    cells = collect()
    for lang in ["de", "en"]:
        out_name = BASE / f"dataset_{lang}.jsonl"
        existing = {json.loads(l)["input"] for l in out_name.open(encoding="utf-8")}
        added = 0
        with out_name.open("a", encoding="utf-8") as f:
            for grade in ["34", "56", "78", "910", "1112"]:
                items = cells.get((grade, lang), [])
                for it in items:
                    if it["input"] not in existing:
                        row = {"grade": GRADES[grade], "input": it["input"], "target": it["target"]}
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        existing.add(it["input"])
                        added += 1
        print(f"{out_name.name}: +{added} neue Zeilen angefuegt")

if __name__ == "__main__":
    main()