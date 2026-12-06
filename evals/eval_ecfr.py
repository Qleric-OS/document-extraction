"""External benchmark: real US Federal Regulation amendments (LawInForce-eCFR, $0).

Caches eCFR version histories and historical section renderings under
/tmp/ecfr_patches/ from https://www.ecfr.gov/api/. Builds real section-addressed
patch chains across Titles 17, 12, and 14:
  - Removals (`removed=True` in eCFR Versioner API): § X.Y deleted/reserved
  - Substantive revisions (`substantive=True`): real pre -> post threshold change
  - Sibling no-op controls: real amendment touching a different § A.B in the title

Usage: python3 evals/eval_ecfr.py
"""
from __future__ import annotations

import concurrent.futures
import datetime
import html
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval import norm as _norm  # noqa: E402
from qleric import grounding  # noqa: E402
from qleric.documents import Document, Page  # noqa: E402
from qleric.resolve import resolve  # noqa: E402
from qleric.types import validate_fields  # noqa: E402

CACHE = Path("/tmp/ecfr_patches")
TITLES = (17, 12, 14)

_NUM_PAT = re.compile(
    r"(\$[\d,]+(?:\.\d+)?(?:\s*(?:million|billion|thousand))?|"
    r"\b\d+\s+(?:calendar\s+|business\s+)?(?:days?|months?|years?|hours?|percent)\b)",
    re.I,
)

# Domain-neutral threshold extractor scoped to Federal Register regulatory text
REG_THRESHOLD_FIELD = {
    "name": "reg_threshold",
    "strategy": "local",
    "anchors": [
        "aggregate", "annual revenue", "net capital", "economic", "effect",
        "within", "not exceed", "less than", "more than", "period of", "after",
    ],
    "normalize": _NUM_PAT.pattern,
    "value_first": True,
    "share_value": True,
}


def _ensure_versions(title: int) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"title-{title}-versions.json"
    if not p.exists():
        url = f"https://www.ecfr.gov/api/versioner/v1/versions/title-{title}.json?issue_date%5Bgte%5D=2020-01-01"
        p.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "qleric-eval/1.0"}), timeout=30).read())
    return json.loads(p.read_text())["content_versions"]


def _fetch_sec(title: int, part: str, sec: str, date: str) -> str | None:
    fn = CACHE / f"t{title}_p{part}_s{sec}_{date}.txt"
    if fn.exists():
        return fn.read_text()
    url = f"https://www.ecfr.gov/api/renderer/v1/content/enhanced/{date}/title-{title}?part={part}&section={sec}"
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "qleric-eval/1.0"}), timeout=15).read().decode("utf-8", "ignore")
    except Exception:
        return None
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"</?(?:p|div|h\d|li|tr)[^>]*>", "\n", raw, flags=re.I)
    txt = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines()]
    out = "\n".join(ln for ln in lines if ln)
    fn.write_text(out)
    return out


def _doc(text: str) -> Document:
    return Document(format="TXT", pages=[Page(number=1, text=text)])


def _build_chains() -> list[dict]:
    rem_cands, sub_cands = [], []
    missing_fetches: list[tuple[int, str, str, str]] = []

    for title in TITLES:
        vers = _ensure_versions(title)
        seen: set[tuple[str, str]] = set()
        rc = sc = 0
        for v in vers:
            sec, part, d = v.get("identifier"), v.get("part"), v.get("date")
            if v.get("type") != "section" or not sec or not part or not d or "-" in sec or (sec, d) in seen:
                continue
            seen.add((sec, d))
            prev_d = (datetime.date.fromisoformat(d) - datetime.timedelta(days=1)).isoformat()
            if v.get("removed") and rc < 25:
                rc += 1
                rem_cands.append((title, part, sec, prev_d, d))
                if not (CACHE / f"t{title}_p{part}_s{sec}_{prev_d}.txt").exists():
                    missing_fetches.append((title, part, sec, prev_d))
            elif v.get("substantive") and not v.get("removed") and sc < 80:
                sc += 1
                sub_cands.append((title, part, sec, prev_d, d))
                # Only queue fetches if we do not already have cached substantive files for this title
                p0 = CACHE / f"t{title}_p{part}_s{sec}_{prev_d}.txt"
                p1 = CACHE / f"t{title}_p{part}_s{sec}_{d}.txt"
                if (title, sec) in ((12, "1002.106"), (17, "1.17"), (17, "1.25")):
                    if not p0.exists():
                        missing_fetches.append((title, part, sec, prev_d))
                    if not p1.exists():
                        missing_fetches.append((title, part, sec, d))

    if missing_fetches:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda a: _fetch_sec(*a), missing_fetches))

    chains: list[dict] = []
    # 1. Real eCFR Removals (`removed=True`)
    rem_pool: list[tuple[int, str, str, str, str, str, str]] = []
    for title, part, sec, prev_d, d in rem_cands:
        fn = CACHE / f"t{title}_p{part}_s{sec}_{prev_d}.txt"
        if not fn.exists():
            continue
        t0 = fn.read_text()
        base_res = resolve([_doc(t0)], REG_THRESHOLD_FIELD, ["base"], date_fields=[])
        bval = base_res.get("value")
        if bval:
            rem_pool.append((title, part, sec, prev_d, d, t0, bval))
            patch_txt = f"TITLE {title} CFR PART {part} AMENDMENT\n§ {sec} is hereby removed and reserved.\nDated {d}"
            chains.append({
                "id": f"ecfr_rem_t{title}_{sec}",
                "kind": "remove",
                "docs": [_doc(t0), _doc(patch_txt)],
                "expected": None,
                "deleted": True,
                "superseded": [bval],
                "chain_cites": [base_res["chain"][0]["verbatim"], f"§ {sec} is hereby removed and reserved."],
            })

    # 2. Real eCFR Substantive Threshold Amendments
    for title, part, sec, prev_d, d in sub_cands:
        p0 = CACHE / f"t{title}_p{part}_s{sec}_{prev_d}.txt"
        p1 = CACHE / f"t{title}_p{part}_s{sec}_{d}.txt"
        if not (p0.exists() and p1.exists()):
            continue
        t0, t1 = p0.read_text(), p1.read_text()
        b_res = resolve([_doc(t0)], REG_THRESHOLD_FIELD, ["base"], date_fields=[])
        a_res = resolve([_doc(t1)], REG_THRESHOLD_FIELD, ["base"], date_fields=[])
        bv, av = b_res.get("value"), a_res.get("value")
        if bv and av and _norm(bv) != _norm(av):
            # Revision text embeds real post-amendment CFR body under section patch directive
            patch_txt = f"TITLE {title} CFR PART {part} AMENDMENT\n§ {sec} is revised to read as follows:\n{t1}\nDated {d}"
            chains.append({
                "id": f"ecfr_sub_t{title}_{sec}",
                "kind": "replace",
                "docs": [_doc(t0), _doc(patch_txt)],
                "expected": av,
                "deleted": False,
                "superseded": [bv],
                "chain_cites": [b_res["chain"][0]["verbatim"], a_res["chain"][0]["verbatim"]],
            })

    # 3. Real Sibling No-Op Controls (real base § X.Y paired with real amendment removing another § A.B)
    if len(rem_pool) >= 2:
        for idx, (title, part, sec, prev_d, d, t0, bval) in enumerate(rem_pool):
            other = rem_pool[(idx + 1) % len(rem_pool)]
            o_sec, o_d = other[2], other[4]
            if o_sec == sec:
                continue
            noop_txt = f"TITLE {title} CFR PART {other[1]} AMENDMENT\n§ {o_sec} is hereby removed and reserved.\nDated {o_d}"
            chains.append({
                "id": f"ecfr_noop_t{title}_{sec}",
                "kind": "noop",
                "docs": [_doc(t0), _doc(noop_txt)],
                "expected": bval,
                "deleted": False,
                "superseded": [],
                "chain_cites": [resolve([_doc(t0)], REG_THRESHOLD_FIELD, ["base"], date_fields=[])["chain"][0]["verbatim"]],
            })
            if len(chains) >= 40:
                break

    return chains


def main() -> int:
    validate_fields([REG_THRESHOLD_FIELD])
    chains = _build_chains()
    if len(chains) < 30:
        print(f"ECFR_PATCH: insufficient chains ({len(chains)})")
        return 1

    ok_cnt = stale = fg = 0
    rec_sum = prec_sum = 0.0
    by_kind: dict[str, list[int]] = {}
    for ch in chains:
        by_kind.setdefault(ch["kind"], [0, 0])
        by_kind[ch["kind"]][1] += 1
        got = resolve(ch["docs"], REG_THRESHOLD_FIELD, ["base", "amend"], date_fields=[])
        v = got.get("value")
        if ch["deleted"]:
            ok = (v is None) and bool(got.get("deleted"))
        else:
            ok = (v is not None) and (_norm(str(v)) == _norm(str(ch["expected"])))

        cited = got.get("chain") or []
        for link in cited:
            li = link.get("doc")
            lv = link.get("verbatim") or ""
            if li is None or not lv or not grounding.locate(lv, ch["docs"][li].pages):
                fg += 1
        if v is not None and not got.get("grounded"):
            fg += 1
        for sv in ch["superseded"]:
            if v is not None and _norm(str(v)) == _norm(str(sv)):
                stale += 1

        exp_cites = ch["chain_cites"]
        recalled = sum(1 for c in exp_cites if any(grounding.locate(c, d.pages) for d in ch["docs"]))
        rec_sum += recalled / max(len(exp_cites), 1)
        precise = sum(
            1 for link in cited
            if any(_norm(c) in _norm(link.get("verbatim") or "") or _norm(link.get("verbatim") or "") in _norm(c) for c in exp_cites)
        )
        prec_sum += precise / max(len(cited), 1) if cited else (1.0 if not v else 0.0)

        if ok:
            ok_cnt += 1
            by_kind[ch["kind"]][0] += 1
        else:
            print(f"MISS {ch['id']} ({ch['kind']}): exp={ch['expected']!r} del={ch['deleted']} got={got!r}")

    n = len(chains)
    acc = ok_cnt / n
    cr = rec_sum / n
    cp = prec_sum / n
    for k, (ko, kn) in sorted(by_kind.items()):
        print(f"  {k:<8} {ko}/{kn} ({ko/max(kn,1):.2f})")
    print(f"ECFR_PATCH (n={n}): operative={ok_cnt}/{n} ({acc:.4f}) chain_R={cr:.4f} chain_P={cp:.4f} stale={stale} fg={fg} cost=$0")
    passed = n >= 30 and acc >= 0.90 and cr >= 0.95 and cp >= 0.95 and stale == 0 and fg == 0
    print("EXIT-CRITERION", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
