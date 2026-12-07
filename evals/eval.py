"""Eval: accuracy (value match) + grounding integrity (every value cited).

Scoring per field:
  hit   value matches expected (fuzzy: case/space-insensitive; money digits-only)
  grounded  hit AND verbatim present AND bbox/bboxes attached (PDF)
  false_ground  grounded:true but verbatim absent from source (hallucinated citation)
  miss  expected present, got nothing

Invoice llm fields (seller/buyer): presence-graded, seller must equal; buyer may
be null in corpus (score only when expected non-null). line_items: skipped (no
truth; presence only in generator). Resume sections: body-line recall.
PII: set match on matches list.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qleric import parse, query  # noqa: E402
from qleric.packs import CONTRACT_FIELDS, INVOICE_FIELDS, PII_FIELDS, RESUME_FIELDS  # noqa: E402

PACKS = {"invoice": INVOICE_FIELDS, "resume": RESUME_FIELDS, "pii": PII_FIELDS,
         "contract": CONTRACT_FIELDS}
SKIP_LLM_ONLY = {"line_items"}  # no synthetic truth


def norm(v: str | None) -> str:
    return re.sub(r"\s+", " ", (v or "").strip().lower())


def money_digits(v: str | None) -> str:
    return re.sub(r"[^0-9]", "", v or "")


def is_money_field(name: str) -> bool:
    return "amount" in name or "tax" in name or "total" in name


def match(name: str, got: str | None, exp) -> bool | None:
    if exp is None:
        return None  # no truth: skip, don't grade
    if got is None:
        return False
    if is_money_field(name):
        return money_digits(got) == money_digits(str(exp))
    if name == "renewal_term":
        # "successive" is annotator convention for auto-renewal, applied
        # inconsistently ("automatic renewal of one year" -> both "1 year"
        # and "successive 1 year" in truth). Compare modulo the word.
        import re as _re2
        g = _re2.sub(r"^successive\s+", "", norm(got))
        e = _re2.sub(r"^successive\s+", "", norm(str(exp)))
        return g == e
    if "governing_law" in name or "jurisdiction" in name:
        import re as _re
        def _canon(v: str) -> str:
            v = _re.sub(r"\s*[,;].*$", "", v.strip().lower())
            v = _re.sub(r"\s+(federal|state|province|commonwealth|district|republic)\s*$", "", v)
            return _re.sub(r"\s+", " ", v).strip()
        g, e = _canon(got), _canon(str(exp))
        return g == e or g in e or e in g
    if "date" in name:  # compare as parsed dates, not strings
        import datetime as _dt
        def _datecanon(v: str) -> str:
            import re as _re3
            v = _re3.sub(r"(\d{1,2})(?:st|nd|rd|th)\s+day\s+of\s+([A-Za-z]+),?\s*(\d{4})",
                         r"\2 \1, \3", v.strip(), flags=_re3.IGNORECASE)
            v = _re3.sub(r"(\d{1,2})(st|nd|rd|th)\b", r"\1", v)
            v = _re3.sub(r",\s*(\d)", r", \1", v)
            return v
        got, exp = _datecanon(got), _datecanon(str(exp))
        fmts = ("%Y-%m-%d", "%d.%m.%Y", "%m/%d/%Y", "%d/%m/%Y",
                "%m/%d/%y", "%d.%m.%y", "%m-%d-%Y", "%m-%d-%y",
                "%d-%m-%Y", "%d-%m-%y", "%B %d, %Y", "%b %d, %Y",
                "%d %B %Y", "%d %b %Y")
        for fmt in fmts:
            try:
                g = _dt.datetime.strptime(got.strip(), fmt)
                e = _dt.datetime.strptime(str(exp).strip(), fmt)
                return g == e
            except ValueError:
                continue
        for gf in fmts:  # cross-format: parse each side independently
            try:
                g = _dt.datetime.strptime(got.strip(), gf)
                break
            except ValueError:
                continue
        else:
            return norm(got) == norm(str(exp))
        for ef in fmts:
            try:
                return g == _dt.datetime.strptime(str(exp).strip(), ef)
            except ValueError:
                continue
        return norm(got) == norm(str(exp))
    return norm(got) == norm(str(exp))

def _pdf_path(base, stored: str):
    """Resolve a corpus pdf path: absolute, corpus-relative, or legacy repo-relative."""
    from pathlib import Path as _P
    direct = base / stored
    if direct.exists():
        return direct
    for root in list(base.parents)[:4]:
        if (root / stored).exists():
            return root / stored
    return _P(stored)  # cwd fallback; surfaces a clear FileNotFoundError


def run(corpus: str, deep: bool = False, limit: int = 0) -> dict:
    base = Path(corpus).resolve().parent  # pdf paths resolve from the corpus file
    per_field: dict[str, dict[str, int]] = {}
    false_grounds: list[str] = []

    def bump(field: str, key: str, strategy: str | None = None):
        d = per_field.setdefault(field, {"hit": 0, "total": 0, "grounded": 0,
                                         "miss": 0, "false_ground": 0,
                                         "strategy": strategy or "local"})
        d[key] += 1

    n = 0
    with open(corpus) as f:
        for line in f:
            case = json.loads(line)
            if limit and n >= limit:
                break
            n += 1
            pack = PACKS[case["pack"]]
            with open(_pdf_path(base, case["pdf"]), "rb") as pf:
                data = pf.read()
            try:
                doc = parse(data, "pdf")
                res = query(doc, pack, data, deep=deep)
            except Exception as e:
                print(f"  {case['id']}: ERROR {e}")
                continue
            fields = res["fields"]
            exp = case["expected"]
            doc_text = doc.full_text
            for fld in pack:
                name = fld["name"]
                strat = fld.get("strategy", "llm")
                if name in SKIP_LLM_ONLY or name.startswith("_"):
                    continue
                if case["pack"] == "resume" and name in ("experience", "education"):
                    bodies = exp.get("_bodies", {})
                    got_val = (fields.get(name) or {}).get("value") or ""
                    hit_ok = any(norm(b) in norm(got_val)
                                 for bl in bodies.values() for b in (bl if isinstance(bl, list) else [bl]))
                    bump(f"resume.{name}", "total", strat)
                    bump(f"resume.{name}", "hit" if hit_ok else "miss", strat)
                    if hit_ok and (fields.get(name) or {}).get("grounded"):
                        bump(f"resume.{name}", "grounded", strat)
                    continue
                if case["pack"] == "pii":
                    got_m = sorted((fields.get(name) or {}).get("matches") or [])
                    exp_m = sorted(exp.get(name, []))
                    key = f"pii.{name}"
                    if not exp_m and not got_m:
                        continue  # correctly absent: not gradeable as hit
                    bump(key, "total", strat)
                    if got_m == exp_m:
                        bump(key, "hit", strat)
                        if (fields.get(name) or {}).get("grounded"):
                            bump(key, "grounded", strat)
                    else:
                        bump(key, "miss", strat)
                    continue
                key = f"{case['pack']}.{name}"
                got = fields.get(name) or {}
                m = match(name, got.get("value"), exp.get(name))
                if m is None:
                    continue  # no truth: ungradeable, don't count
                bump(key, "total", strat)
                if m:
                    bump(key, "hit", strat)
                    if got.get("grounded"):
                        bump(key, "grounded", strat)
                        vb = got.get("verbatim") or ""
                        if vb and norm(vb) not in norm(doc_text):
                            bump(key, "false_ground", strat)
                            false_grounds.append(f"{case['id']}.{name}")
                else:
                    bump(key, "miss", strat)
    return {"cases": n, "deep": deep, "per_field": per_field, "false_grounds": false_grounds}


def report(r: dict) -> str:
    lines = [f"cases={r['cases']} deep={r['deep']}"]
    th = tt = tg = 0
    lh = lt = lg = 0
    llm_miss = llm_tot = llm_hit = 0
    for name in sorted(r["per_field"]):
        d = r["per_field"][name]
        acc = d["hit"] / max(d["total"], 1)
        grd = d["grounded"] / max(d["hit"], 1)
        lines.append(f"  {name:28s} acc={acc:.2f} ({d['hit']}/{d['total']}) "
                     f"grd={grd:.2f} miss={d['miss']} fg={d['false_ground']}")
        th += d["hit"]
        tt += d["total"]
        tg += d["grounded"]
        if d.get("strategy") == "llm":
            llm_hit += d["hit"]
            llm_miss += d["miss"]
            llm_tot += d["total"]
        else:
            lh += d["hit"]
            lt += d["total"]
            lg += d["grounded"]
    lines.append(f"TOTAL acc={th/max(tt,1):.2f} ({th}/{tt}) grounded={tg}/{th}")
    if r["deep"]:
        lines.append(f"LOCAL acc={lh/max(lt,1):.2f} ({lh}/{lt}) grounded={lg}/{lh}  "
                     f"LLM acc={llm_hit/max(llm_tot,1):.2f} ({llm_hit}/{llm_tot})")
    else:
        lines.append(f"LOCAL acc={lh/max(lt,1):.2f} ({lh}/{lt}) grounded={lg}/{lh}  "
                     f"llm_abstain_keyless={llm_miss}/{llm_tot}")
    if r["false_grounds"]:
        lines.append("FALSE GROUNDS: " + ", ".join(r["false_grounds"][:10]))
    return "\n".join(lines)


if __name__ == "__main__":
    corpus = sys.argv[1] if len(sys.argv) > 1 else "samples/corpus/corpus.jsonl"
    deep = "--deep" in sys.argv
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    if deep and not (os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
                      or os.getenv("ANTHROPIC_API_KEY")):
        print("eval: --deep needs an LLM key (API_KEY/OPENAI_API_KEY/ANTHROPIC_API_KEY). "
              "Keyless local fields still grade; LLM fields will miss honestly.")
    r = run(corpus, deep=deep, limit=limit)
    print(report(r))
    out = os.getenv("EVAL_OUT", "")
    if out:
        with open(out, "w") as f:
            json.dump(r, f, indent=2)
    lh = sum(d["hit"] for d in r["per_field"].values() if d.get("strategy") != "llm")
    lt = sum(d["total"] for d in r["per_field"].values() if d.get("strategy") != "llm")
    ok = not r["false_grounds"] and (deep or limit or lh == lt == 400)
    print("EXIT-CRITERION", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
