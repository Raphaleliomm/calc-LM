# -*- coding: utf-8 -*-
"""Lädt öffentliche Mathe-Textaufgaben-Datensätze und konvertiert sie ins Projektformat.

Projektformat (siehe Datasets/dataset_{en,de}.jsonl):
    {"grade": "3-4" | "5-6" | "7-8" | "9-10" | "11-12",
     "input": "<Textaufgabe / Problemstellung>",
     "target": "<kompakter Term / Gleichung>"}

Quellen (kürzel – sprache – beschreibung – lizenz):
    svamp      en   SVAMP-Challenge (1000 Probleme, Klasse 3-4)       MIT
    asdiv      en   ASDiv: 2305 diverse Textaufgaben (Klassen 3-6)    CC BY-NC 4.0 (!)
    gsm8k      en   7.473 GSM8K-Aufgaben (MIT); Ziel = letzter         MIT
                     Rechenschritt, Klasse abhängig von Schrittzahl
    gsm8k_de   de   7.473+ deutsche GSM8K-Übersetzung inkl.           Apache-2.0
                     Notation, Ziel = letzter Rechenschritt

Optionale Quellen (--extra):
    mathbench_de  de   750 deutsche Rechen-Aufgaben (MIT), Ziel = Ausdruck
    aqua          en   ~90k algebraische Textaufgaben (MIT), Ziel aus rationale

Aufruf:
    python Datasets/fetch_public_data.py                    # nur neue Dateien schreiben
    python Datasets/fetch_public_data.py --append           # zusätzlich ins bestehende Dataset mergen

Ausgabe:  Datasets/_public/dataset_{en,de}_public.jsonl
          (plus Datasets/_public/sources.json mit Quellen-Metadaten)
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pq = None

BASE = Path(__file__).resolve().parent
PUBLIC_DIR = BASE / "_public"
GRADES = ["3-4", "5-6", "7-8", "9-10", "11-12"]

# ---------------------------------------------------------------------------
# Kleine Netzhilfen
# ---------------------------------------------------------------------------

def http_json(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_parquet_url(dataset, config, split):
    """Lies Parquet-URL eines öffentlichen HF-Datasets über datasets-server."""
    key = urllib.parse.quote(dataset, safe="")
    data = http_json(f"https://datasets-server.huggingface.co/parquet?dataset={key}")
    for f in data.get("parquet_files", []):
        if f.get("config") == config and f.get("split") == split:
            return f["url"]
    raise RuntimeError(f"kein parquet für {dataset}/{config}/{split}")


def read_parquet(dataset, config, split):
    if pq is None:
        raise RuntimeError("pyarrow nicht installiert (pip install pyarrow)")
    url = hf_parquet_url(dataset, config, split)
    for attempt in range(3):
        try:
            raw = urllib.request.urlopen(url, timeout=180).read()
            return pq.read_table(io.BytesIO(raw)).to_pylist()
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"parquet-Fehler {url}: {exc}") from exc
            time.sleep(2)


def read_raw(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "fetch_public_data/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")

# ---------------------------------------------------------------------------
# Term-/Gleichungs-Normalisierung
# ---------------------------------------------------------------------------
NUM_OPS = re.compile(r"[\d\s.\-+*,/%()]")           # erlaubte Zeichen in Targets
SAFE = re.compile(r"^[\d\s+\-*/,.(%)=]+$")
OP_SC = {"+", "-", "*", "/"}


def _strip_outer_parens(s):
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    return s
            if depth == 0 and i == len(s) - 1:
                s = s[1:-1].strip()
        if not s:
            break
    return s


def clean_expr(s):
    """Bringt einen Ausdruck auf Projektstil: '76.0 - 25.0' -> '76 - 25'."""
    if not s:
        return ""
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\.0(?=\D|$)", "", s)          # 25.0 -> 25, aber 0.05 bleibt
    s = re.sub(r"(?<=[0-9])\s*\+\s*", " + ", s)
    s = re.sub(r"(?<=[0-9])\s*-\s*", " - ", s)
    s = re.sub(r"(?<=[0-9)])\s*\*\s*", " * ", s)
    s = re.sub(r"(?<=[0-9)])\s*/\s*", " / ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _strip_outer_parens(s)
    return s


# ---------------------------------------------------------------------------
# "="-Regel des Nutzers
# ---------------------------------------------------------------------------
# Nur echte Gleichungen (mit Unbekannten/Funktionen) dürfen ein '=' enthalten.
# Reine Rechenausdrücke wie "3 + 3" werden niemals zu "3 + 3 = 6" erweitert;
# falls eine Quelle so etwas liefert, wird der "= Ergebnis"-Teil entfernt.

NUMERIC_LHS = re.compile(r"^[0-9.,+\-*/()%\s]+$")
NUMERIC_RHS = re.compile(r"^[+-]?[0-9.,\s]+$")


def apply_equals_rule(target):
    """Entfernt '= Ergebnis' bei rein numerischen Ausdrücken, behält echte Gleichungen."""
    if "=" not in target:
        return target
    lhs, _, rhs = target.partition("=")
    lhs, rhs = lhs.strip(), rhs.strip()
    if NUMERIC_RHS.match(rhs) and re.search(r"\d", rhs) and NUMERIC_LHS.match(lhs):
        return clean_expr(lhs)          # "3 + 3 = 6" -> "3 + 3"
    return target                        # echte Gleichung bleibt (x + 2 = 3, cos(0) = 1 ...)


def final_target(raw):
    """Reihenfolge: sauberes Format, dann die =-Regel."""
    return apply_equals_rule(clean_expr(raw))

# ---------------------------------------------------------------------------
# Schritt-/Klassen-Helfer
# ---------------------------------------------------------------------------
ANN_RE = re.compile(r"<<\s*([^=<>]+?)\s*=\s*(-?[\d.,]+)\s*>>")
EQ_STEP_RE = re.compile(
    r"([\(\)\[\]\d.,]+(?:\s*[+\-*/]\s*[\(\)\[\]\d.,]+)+)\s*=\s*-?[\d.,]+"
)
HAS_OP = re.compile(r"[+\-*/%]")


def is_arith(s):
    """Rein numerischer (safe) Ausdruck mit mindestens einer Operation."""
    return bool(s) and bool(SAFE.match(s)) and bool(HAS_OP.search(s)) and re.search(r"\d", s)


def eq_steps_from_text(text):
    """Zerlegt Antworttexte in einzelne numerische Gleichungen -> Liste der LHS-Ausdrücke."""
    pieces = re.split(r"[.;\n]", text or "")
    found = []
    for p in pieces:
        p = p.strip()
        m = EQ_STEP_RE.fullmatch(p)
        if m and SAFE.match(m.group(1)):
            found.append(clean_expr(m.group(1)))
    return found


def ann_steps_from_text(text):
    """Liefert (list_of_exprs, step_count) aus <<...=...>>-Annotationen (GSM8K-Stil)."""
    exprs, steps = [], 0
    for m in ANN_RE.finditer(text or ""):
        steps += 1
        e = m.group(1).strip()
        if is_arith(e):
            exprs.append(clean_expr(e))
    return exprs, steps


def target_from_answer(answer, equation_solution=None):
    """Extrahiert kompaktes Ziel-Expr und Schrittzahl aus einer Lösung."""
    exprs = eq_steps_from_text(equation_solution) if equation_solution else []
    steps = len(exprs)
    if not exprs:
        exprs, steps = ann_steps_from_text(answer)
    if not exprs:
        # Fallback: Zahlen mit OP vor "=" im reinen Text
        exprs = eq_steps_from_text(answer)
        steps = max(steps, len(exprs))
    if not exprs:
        return "", 0
    return exprs[-1], max(len(exprs), steps) if steps < len(exprs) else steps


def grade_for_steps(n):
    """Eine Stufe -> 3-4, zwei bis vier -> 5-6, mehr -> 7-8."""
    if n <= 1:
        return "3-4"
    if n <= 4:
        return "5-6"
    return "7-8"


# ---------------------------------------------------------------------------
# Quellen
# ---------------------------------------------------------------------------
SVAMP_URL = "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json"
ASDIV_URL = "https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/master/dataset/ASDiv.xml"


def _unescape(s):
    return s.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&quot;", '"')


def fetch_svamp():
    """SVAMP: 1000 englische Herausforderungen (Klasse 3-4), Gleichungen mit Zahlen."""
    data = json.loads(read_raw(SVAMP_URL))
    out = []
    for item in data:
        body = (item.get("Body") or "").strip()
        q = (item.get("Question") or "").strip()
        tgt = final_target((item.get("Equation") or "").strip())
        if not body or not tgt:
            continue
        out.append({
            "grade": "3-4",
            "input": f"{body} {q}".strip(),
            "target": tgt,
            "source": "svamp",
        })
    return out


def fetch_asdiv():
    """ASDiv: 2305 diverse Textaufgaben mit Formeln (Klassen 1-6)."""
    xml = read_raw(ASDIV_URL)
    out = []
    for attrs, inner in re.findall(r"<Problem([^>]*)>(.*?)</Problem>", xml, re.S):
        gm = re.search(r'Grade="?(\d+)"?', attrs)
        g = int(gm.group(1)) if gm else 3
        grade = "3-4" if g <= 4 else "5-6"
        mbody = re.search(r"<Body>(.*?)</Body>", inner, re.S)
        mq = re.search(r"<Question>(.*?)</Question>", inner, re.S)
        mf = re.search(r"<Formula>(.*?)</Formula>", inner, re.S)
        if not (mbody and mq and mf):
            continue
        formula = _unescape(mf.group(1).strip())
        if not SAFE.match(formula) or "=" not in formula:
            continue
        tgt = final_target(formula)
        if not tgt:
            continue
        inp = _unescape(f"{mbody.group(1).strip()} {mq.group(1).strip()}")
        out.append({"grade": grade, "input": inp.strip(), "target": tgt, "source": "asdiv"})
    return out


def fetch_gsm8k():
    """GSM8K (train): letzter Rechenschritt als Ziel, Klasse nach Schrittzahl."""
    rows = read_parquet("openai/gsm8k", "main", "train")
    out = []
    for r in rows:
        target, steps = target_from_answer(r.get("answer") or "")
        q = (r.get("question") or "").strip()
        if not q or not target:
            continue
        out.append({"grade": grade_for_steps(steps), "input": q, "target": target,
                    "source": "gsm8k"})
    return out


def fetch_gsm8k_de():
    """Deutsche GSM8K-Übersetzung (train+test) mit Rechenschritten."""
    rows = []
    for split in ("train", "test"):
        rows += read_parquet("math-across-languages/gsm8k-translated", "de", split)
    out = []
    for r in rows:
        target, steps = target_from_answer(r.get("answer") or "")
        q = (r.get("question") or "").strip()
        if not q or not target:
            continue
        out.append({"grade": grade_for_steps(steps), "input": q, "target": target,
                    "source": "gsm8k_de"})
    return out


def fetch_mathbench_de():
    """Mathbench-German: 750 deutsche Rechenaufgaben, Ziel = Ausdruck aus der Aufgabe."""
    rows = read_parquet("8Fai/Mathbench-German", "default", "test")
    pat = re.compile(r"(-?\d+(?:,\d+)?(?:\s*[+\-*:/]\s*\(?-?\d+(?:,\d+)?\)?)+)")
    out = []
    for r in rows:
        conv = r.get("conversation") or []
        user_text = ""
        for m in conv:
            if m.get("role") == "user":
                user_text = (m.get("content") or "").strip()
                break
        mm = pat.search(user_text.replace(":", "/"))
        if not mm:
            continue
        expr = mm.group(1).strip()
        if not is_arith(expr):
            continue
        out.append({"grade": "3-4", "input": user_text, "target": clean_expr(expr),
                    "source": "mathbench_de"})
    return out


def fetch_aqua():
    """AQuA: algebraische Textaufgaben (~90k), Ziel = letzte numerische Gleichung."""
    url = "https://raw.githubusercontent.com/deepmind/AQuA/master/train.json"
    data = json.loads(read_raw(url))
    pat = re.compile(r"(\(?-?\d+(?:\.\d+)?[\d.,\s+\-*/()]*?)\s*=\s*-?\d[\d.,]*")
    out = []
    for item in data:
        rationale = item.get("rationale") or ""
        q = (item.get("question") or "").strip()
        found = None
        for line in rationale.splitlines():
            for m in pat.finditer(line):
                lhs = m.group(1).strip()
                if SAFE.match(lhs) and HAS_OP.search(lhs):
                    found = clean_expr(lhs)
        if not q or not found:
            continue
        out.append({"grade": "9-10", "input": q, "target": apply_equals_rule(found),
                    "source": "aqua"})
    return out


# ---------------------------------------------------------------------------
# Hauptprogramm
# ---------------------------------------------------------------------------
SOURCE_INFO = {
    "svamp":       {"lang": "en", "license": "MIT", "desc": "SVAMP: 1000 Herausforderungs-Textaufgaben (Kl. 3-4), Gleichungen mit konkreten Zahlen",
                    "url": "https://github.com/arkilpatel/SVAMP",
                    "paper": "Patel et al., NAACL 2021"},
    "asdiv":       {"lang": "en", "license": "CC BY-NC 4.0 (nur nicht-kommerziell!)",
                    "desc": "ASDiv: 2305 diverse Textaufgaben mit Formeln (Kl. 1-6)",
                    "url": "https://github.com/chaochun/nlu-asdiv-dataset",
                    "paper": "Miao et al., ACL 2020"},
    "gsm8k":       {"lang": "en", "license": "MIT", "desc": "GSM8K: 7.473 englische Textaufgaben, Ziel = letzter Rechenschritt",
                    "url": "https://github.com/openai/grade-school-math",
                    "paper": "Cobbe et al., 2021"},
    "gsm8k_de":    {"lang": "de", "license": "abgeleitet von GSM8K (MIT), Spiegel-Lizenz 'other'",
                    "desc": "Deutsche GSM8K-Übersetzung (7.473 train + 1.319 test) mit CoT",
                    "url": "https://huggingface.co/datasets/math-across-languages/gsm8k-translated",
                    "paper": "Cobbe et al., 2021 (deutsch übersetzt)"},
    "mathbench_de": {"lang": "de", "license": "MIT", "desc": "Mathbench-German: 750 deutsche Rechenaufgaben",
                     "url": "https://huggingface.co/datasets/8Fai/Mathbench-German"},
    "aqua":        {"lang": "en", "license": "MIT", "desc": "AQuA: ~90k algebraische Textaufgaben, Ziel = letzte numerische Gleichung",
                    "url": "https://github.com/deepmind/AQuA",
                    "paper": "Ling et al., ACL 2017"},
}
DEFAULT_SOURCES = ["svamp", "asdiv", "gsm8k", "gsm8k_de"]
EXTRA_SOURCES = ["mathbench_de", "aqua"]

NUMERIC_EQ_TARGET = re.compile(r"^[\d.,+\-*/()%\s]+ = -?\d[\d.,]*$")
BAD_INPUT_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _norm_key(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def _collect(only, extras, max_per_source, seed):
    sources = [s for s in DEFAULT_SOURCES if s in (only or DEFAULT_SOURCES)]
    if extras:
        sources += [s for s in EXTRA_SOURCES if s in extras]
    by_lang = {"en": [], "de": []}
    global_keys = {"en": set(), "de": set()}
    stats = {}
    for name in sources:
        info = SOURCE_INFO[name]
        lang = info["lang"]
        print(f"[{name}] lade {info['desc']} ...")
        rows = globals()[f"fetch_{name}"]()
        if max_per_source:
            random.Random(seed).shuffle(rows)
            rows = rows[:max_per_source]
        kept = []
        for r in rows:
            key = _norm_key(r["input"])
            if not key or key in global_keys[lang]:
                continue
            if NUMERIC_EQ_TARGET.match((r["target"] or "").strip()):
                continue  # Nutzer-Regel: rein numerische "= result" werden nie übernommen
            global_keys[lang].add(key)
            kept.append(r)
        print(f"   -> {len(kept)} Einträge (nach Dedup + Regeln)")
        by_lang[lang].extend(kept)
        stats[name] = {g: sum(1 for r in kept if r["grade"] == g) for g in GRADES}
        stats[name]["TOTAL"] = len(kept)
    return by_lang, stats


def _grade_idx(grade):
    try:
        return GRADES.index(grade)
    except ValueError:
        return len(GRADES)


def _audit(by_lang):
    """Prüft, dass kein Target der Form 'numerischer Ausdruck = Ergebnis' existiert."""
    bad = []
    for lang in ("en", "de"):
        for r in by_lang[lang]:
            t = (r.get("target") or "").strip()
            if NUMERIC_EQ_TARGET.match(t):
                bad.append((lang, r["input"][:60], t))
    return bad


def _load_existing(path):
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _save_public(by_lang, stats, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "de"):
        rows = by_lang[lang]
        path = outdir / f"dataset_{lang}_public.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"grade": r["grade"], "input": r["input"],
                                    "target": r["target"]}, ensure_ascii=False) + "\n")
        print(f"geschrieben: {path.name} ({len(rows)} Zeilen)")
    meta = {}
    for name, info in SOURCE_INFO.items():
        if name in stats:
            meta[name] = {**info, "grades": {g: stats[name].get(g, 0) for g in GRADES},
                          "rows_added": stats[name]["TOTAL"]}
    with open(outdir / "sources.json", "w", encoding="utf-8") as f:
        json.dump({"howto_append": "python Datasets/fetch_public_data.py --append",
                   "sources": meta}, f, ensure_ascii=False, indent=2)
    print(f"Metadaten: {outdir / 'sources.json'}")


def _append_to_datasets(by_lang):
    import shutil
    for lang in ("en", "de"):
        path = BASE / f"dataset_{lang}.jsonl"
        if not path.exists():
            continue
        existing = _load_existing(path)
        keys = {_norm_key(r["input"]) for r in existing}
        new = [r for r in by_lang[lang] if _norm_key(r["input"]) not in keys]
        if not new:
            print(f"[append] [{lang}] nichts Neues")
            continue
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        combined = existing + new
        combined.sort(key=lambda r: _grade_idx(r.get("grade", "")))
        with open(path, "w", encoding="utf-8") as f:
            for r in combined:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[append] +{len(new)} Zeilen an {path.name} (gesamt {len(combined)}), "
              f"Backup: {path.name}.bak")


def _print_report(stats):
    print()
    print("=" * 64)
    print("ÜBERSICHT NEUE TRAININGSDATEN  (je Quelle x Klasse)")
    print("=" * 64)
    header = f"{'Quelle':<11}{'Sprache':<9}" + "".join(f"{g:>7}" for g in GRADES) + f"{'Σ':>8}"
    print(header)
    print("-" * 64)
    totals = {"en": 0, "de": 0}
    for name, info in SOURCE_INFO.items():
        if name not in stats:
            continue
        row = f"{name:<11}{info['lang']:<9}"
        for g in GRADES:
            row += f"{stats[name].get(g, 0):>7}"
        row += f"{stats[name]['TOTAL']:>8}"
        print(row)
        totals[info["lang"]] += stats[name]["TOTAL"]
    print("-" * 64)
    for lang in ("en", "de"):
        print(f"{'SUMME ' + lang:<11}{'':9}" + f"{totals[lang]:>43}")
    print("=" * 64)
    for name in stats:
        print(f"  Lizenz {name}: {SOURCE_INFO[name]['license']}")


def main():
    ap = argparse.ArgumentParser(
        description="Öffentliche Mathe-Textaufgaben ins Projekt-JSONL-Format überführen",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, choices=DEFAULT_SOURCES + EXTRA_SOURCES,
                    help="nur diese Quellen verwenden")
    ap.add_argument("--extra", nargs="*", default=None, choices=EXTRA_SOURCES,
                    help="optionale Quellen zusätzlich laden")
    ap.add_argument("--max-per-source", type=int, default=0, metavar="N",
                    help="pro Quelle höchstens N zufällig gewählte Einträge")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default=str(PUBLIC_DIR))
    ap.add_argument("--append", action="store_true",
                    help="neue Zeilen in Datasets/dataset_{en,de}.jsonl mergen (Backup .bak)")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    by_lang, stats = _collect(args.only, args.extra, args.max_per_source, args.seed)

    bad = _audit(by_lang)
    if bad:
        print(f"\nWARNUNG: {len(bad)} Targets verstoßen gegen die =-Regel und werden "
              f"verworfen:")
        for lang, inp, t in bad[:10]:
            print(f"  [{lang}] {inp!r} -> {t!r}")
        for lang in ("en", "de"):
            by_lang[lang] = [r for r in by_lang[lang]
                             if not NUMERIC_EQ_TARGET.match((r.get("target") or "").strip())]
    else:
        print("\nAudit: keine rein numerischen '= result'-Targets - Regel eingehalten [OK]")

    _save_public(by_lang, stats, args.outdir)
    if args.append:
        _append_to_datasets(by_lang)
    _print_report(stats)


if __name__ == "__main__":
    main()