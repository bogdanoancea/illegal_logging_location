#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_location_nlp.py
=======================
NLP-based location extractor for Romanian protest records, with a
full comparison against the gazetteer method.

NLP approach — no pre-trained models, no external libraries beyond
pandas / numpy.  The method is linguistically motivated:

  Stage 1  — Tokenisation & sentence segmentation
  Stage 2  — Proper-noun candidate detection
             (capitalised token sequences in Romanian text)
  Stage 3  — Geographic context scoring
             (prepositions, administrative trigger words, distance
              to trigger in token stream)
  Stage 4  — Candidate ranking & best-span selection
  Stage 5  — County normalisation
             (lightweight post-resolution: map extracted string to a
              canonical county name using the same folding trick as
              the gazetteer, but applied to the *extracted* span, not
              a predefined list — so unknown places are kept as-is)

The key difference from the gazetteer:
  * The NLP extractor can find ANY properly-capitalised place name,
    including names NOT in the gazetteer, informal names, misspellings,
    and micro-localities.
  * Precision is lower (capitalised words include organisation names,
    personal names, etc.) but recall for novel toponyms is higher.

Outputs (written to --outdir):
  nlp_results.csv              per-record NLP predictions
  comparison.csv               side-by-side gazetteer vs NLP
  comparison_summary.txt       agreement statistics
  disagreement_sample.csv      50 rows where methods differ

Usage:
  python extract_location_nlp.py \
      --input  protests_with_location.csv \
      --outdir output_nlp_comparison
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

# =====================================================================
# 0.  Shared helpers
# =====================================================================

def fold(s: str) -> str:
    """NFKD decompose + strip combining marks + lowercase."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", s.lower())
        if not unicodedata.combining(ch)
    )


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


# =====================================================================
# 1.  Romanian tokeniser
# =====================================================================

# Split on whitespace and punctuation, keep apostrophes inside words
_TOK_RE = re.compile(
    r"[A-Za-zĂÂÎȘȚăâîșțÀ-ÿ\u0100-\u024F]+(?:[-'][A-Za-zĂÂÎȘȚăâîșțÀ-ÿ\u0100-\u024F]+)*"
    r"|\d+|[^\w\s]",
    re.UNICODE,
)


def tokenise(text: str) -> List[Tuple[str, int, int]]:
    """
    Returns list of (token_string, start_char, end_char).
    """
    return [(m.group(), m.start(), m.end()) for m in _TOK_RE.finditer(text or "")]


def sentence_split(text: str) -> List[str]:
    """Naïve sentence splitter on '.', '!', '?', '\n'."""
    return re.split(r"(?<=[.!?\n])\s+", (text or "").strip())


# =====================================================================
# 2.  Romanian geographic trigger vocabulary
# =====================================================================

# Prepositions and determiners that strongly signal a following toponym
GEO_PREPS = {
    "in", "din", "la", "spre", "langa", "aproape",          # în, din, la, spre, lângă, aproape
    "pe", "prin", "pana", "catre",                           # pe, prin, până, către
    "municipiul", "municipiul", "orasul", "oraşul",          # municipiul, orașul
    "comuna", "satul", "judetul", "judetul",                 # comuna, satul, județul
    "judeţul", "jud", "sectorul", "zona",
    "capitala", "centrul", "parcul", "rezervatia",           # centrul, parcul, rezervația
    "padurile", "padurea", "masivul", "muntii",              # pădurile, pădurea, masivul, munții
    "muntele", "vaile", "valea",
    "regiunea", "zona", "aria",
    "localitatea", "localitatile", "cartierul",
    "protestul", "protestele", "manifestatia", "marsul",     # location context from event text
    "manifestantii", "protestatarii",
    "sediul", "prefectura", "primaria", "primariei",
    "fata", "piata", "bulevardul", "strada",                 # în fața, piața
    "parcul", "gradina", "gradina",
}

# Tokens that strongly indicate what follows is NOT a toponym
NON_GEO_TRIGGERS = {
    "domnul", "doamna", "dl", "dna", "prof", "dr",
    "presedintele", "ministrul", "directorul", "senatorul",
    "deputatul", "procurorul", "judecatorul", "avocatul",
    "compania", "firma", "societatea", "asociatia",
    "fundatia", "organizatia", "sindicatul", "partidul",
    "romania",   # avoid capturing "România" alone as a location
}

# Tokens that are good evidence a capitalised span IS a place name
GEO_AFFIXES: List[re.Pattern] = [
    re.compile(r"\b(municipiul|orasul|oraşul|satul|comuna|judetul|judeţul"
               r"|parcul|muntele|muntii|masivul|vaile|valea|aria)\b",
               re.IGNORECASE | re.UNICODE),
]

# County canonical map (fold → display name)
_COUNTY_CANON: Dict[str, str] = {
    fold(c): c for c in [
        "Alba", "Arad", "Argeș", "Bacău", "Bihor", "Bistrița-Năsăud",
        "Botoșani", "Brăila", "Brașov", "Buzău", "Călărași", "Caraș-Severin",
        "Cluj", "Constanța", "Covasna", "Dâmbovița", "Dolj", "Galați",
        "Giurgiu", "Gorj", "Harghita", "Hunedoara", "Ialomița", "Iași",
        "Ilfov", "Maramureș", "Mehedinți", "Mureș", "Neamț", "Olt",
        "Prahova", "Sălaj", "Satu Mare", "Sibiu", "Suceava", "Teleorman",
        "Timiș", "Tulcea", "Vaslui", "Vâlcea", "Vrancea",
        "București", "Ilfov/București",
    ]
}

# City → county mapping for normalisation (same compact list as gazetteer)
_CITY_TO_COUNTY: Dict[str, str] = {
    fold(city): county for city, county in [
        ("București", "Ilfov/București"), ("Cluj-Napoca", "Cluj"),
        ("Timișoara", "Timiș"), ("Iași", "Iași"), ("Constanța", "Constanța"),
        ("Craiova", "Dolj"), ("Brașov", "Brașov"), ("Galați", "Galați"),
        ("Ploiești", "Prahova"), ("Oradea", "Bihor"), ("Brăila", "Brăila"),
        ("Arad", "Arad"), ("Pitești", "Argeș"), ("Sibiu", "Sibiu"),
        ("Bacău", "Bacău"), ("Târgu Mureș", "Mureș"), ("Baia Mare", "Maramureș"),
        ("Buzău", "Buzău"), ("Botoșani", "Botoșani"), ("Satu Mare", "Satu Mare"),
        ("Râmnicu Vâlcea", "Vâlcea"), ("Suceava", "Suceava"),
        ("Piatra Neamț", "Neamț"), ("Deva", "Hunedoara"),
        ("Focșani", "Vrancea"), ("Bistrița", "Bistrița-Năsăud"),
        ("Tulcea", "Tulcea"), ("Reșița", "Caraș-Severin"),
        ("Zalău", "Sălaj"), ("Alexandria", "Teleorman"),
        ("Slobozia", "Ialomița"), ("Giurgiu", "Giurgiu"),
        ("Târgoviște", "Dâmbovița"), ("Alba Iulia", "Alba"),
        ("Sfântu Gheorghe", "Covasna"), ("Miercurea Ciuc", "Harghita"),
        ("Târgu Jiu", "Gorj"), ("Călărași", "Călărași"),
        ("Roman", "Neamț"), ("Hunedoara", "Hunedoara"),
        ("Sebeș", "Alba"), ("Bușteni", "Prahova"), ("Vatra Dornei", "Suceava"),
        ("Rădăuți", "Suceava"), ("Turda", "Cluj"), ("Oravița", "Caraș-Severin"),
        ("Retezat", "Hunedoara"), ("Sinaia", "Prahova"), ("Covasna", "Covasna"),
        ("Câmpina", "Prahova"), ("Predeal", "Brașov"), ("Codlea", "Brașov"),
        ("Zărnești", "Brașov"), ("Săcele", "Brașov"), ("Râșnov", "Brașov"),
        ("Mediaș", "Sibiu"), ("Sighișoara", "Mureș"), ("Reghin", "Mureș"),
        ("Toplița", "Harghita"), ("Borșa", "Maramureș"), ("Câmpeni", "Alba"),
        ("Blaj", "Alba"), ("Bicaz", "Neamț"), ("Năsăud", "Bistrița-Năsăud"),
        ("Fagaras", "Brașov"), ("Făgăraș", "Brașov"), ("Petroșani", "Hunedoara"),
        ("Vulcan", "Hunedoara"), ("Lupeni", "Hunedoara"),
        ("Moinești", "Bacău"), ("Onești", "Bacău"), ("Bârlad", "Vaslui"),
        ("Vaslui", "Vaslui"), ("Adjud", "Vrancea"), ("Tecuci", "Galați"),
        ("Mangalia", "Constanța"), ("Medgidia", "Constanța"),
        ("Fetești", "Ialomița"), ("Comănești", "Bacău"), ("Caracal", "Olt"),
        ("Slatina", "Olt"), ("Drobeta-Turnu Severin", "Mehedinți"),
        ("Turnu Severin", "Mehedinți"), ("Orșova", "Mehedinți"),
        ("Craiova", "Dolj"), ("Timișoara", "Timiș"), ("Azuga", "Prahova"),
        ("Câmpulung", "Argeș"), ("Curtea de Argeș", "Argeș"),
        ("Pitești", "Argeș"), ("Târgu Neamț", "Neamț"),
        ("Vișeu de Sus", "Maramureș"), ("Cavnic", "Maramureș"),
    ]
}


def resolve_county(span: str) -> Optional[str]:
    """
    Try to map a raw extracted span to a canonical county.
    Returns None if the span cannot be resolved.
    """
    f = fold(span)
    if f in _COUNTY_CANON:
        return _COUNTY_CANON[f]
    if f in _CITY_TO_COUNTY:
        return _CITY_TO_COUNTY[f]
    # Try prefix match on county names (handles "județul Suceava" → "Suceava")
    for cf, cn in _COUNTY_CANON.items():
        if cf in f:
            return cn
    return None


# =====================================================================
# 3.  Proper-noun candidate detector
# =====================================================================

def is_capitalised_word(tok: str) -> bool:
    """True if token looks like a proper-noun word (not ALL-CAPS acronym)."""
    if not tok:
        return False
    if not tok[0].isupper():
        return False
    # Allow mixed-case (Cluj-Napoca, Sfântu, etc.) but reject pure acronyms
    # of length > 3 that are all uppercase
    if len(tok) > 3 and tok.isupper():
        return False
    return True


def extract_proper_noun_spans(
    tokens: List[Tuple[str, int, int]],
) -> List[Tuple[str, int, int, int]]:
    """
    Greedily collect maximal capitalised sequences.
    Returns list of (span_text, first_tok_idx, last_tok_idx, span_len_chars).
    Punctuation tokens (hyphens, commas) inside a span are allowed as joiners
    only if immediately flanked by capitalised words.
    """
    spans = []
    i = 0
    n = len(tokens)
    while i < n:
        tok, start, end = tokens[i]
        if not is_capitalised_word(tok):
            i += 1
            continue
        # Start a span
        j = i
        parts = [tok]
        while j + 1 < n:
            nxt_tok, nxt_s, nxt_e = tokens[j + 1]
            # connector: hyphen, dash, or "de/din/lui" between two cap words
            if nxt_tok in ("-", "–", "—"):
                if j + 2 < n and is_capitalised_word(tokens[j + 2][0]):
                    parts.append(nxt_tok)
                    parts.append(tokens[j + 2][0])
                    j += 2
                    continue
                else:
                    break
            if fold(nxt_tok) in {"de", "din", "lui", "cel", "cea"} \
                    and j + 2 < n and is_capitalised_word(tokens[j + 2][0]):
                parts.append(nxt_tok)
                parts.append(tokens[j + 2][0])
                j += 2
                continue
            if is_capitalised_word(nxt_tok):
                parts.append(nxt_tok)
                j += 1
                continue
            break
        span_text = " ".join(parts)
        # Reconstruct with original spacing using char positions
        char_len = tokens[j][2] - start
        spans.append((span_text, i, j, char_len))
        i = j + 1
    return spans


# =====================================================================
# 4.  Context scorer
# =====================================================================

def score_span(
    span_text: str,
    span_first_idx: int,
    tokens: List[Tuple[str, int, int]],
    window: int = 6,
) -> float:
    """
    Score how likely a capitalised span is a geographic name based on:
      +3  direct prepositional trigger (în, din, la, spre…)
      +2  administrative trigger (județul, municipiul, parcul…)
      +1  other geographic context word in window
      -2  personal-name / org trigger in window
      +0.5 per word in span (longer spans = more specific toponyms)
      -0.5 if span == "România" alone (too generic)
    """
    score = 0.0
    left_start = max(0, span_first_idx - window)
    context_tokens = [
        fold(tokens[k][0]) for k in range(left_start, span_first_idx)
    ]

    # Check immediate predecessor
    if context_tokens:
        last = context_tokens[-1]
        if last in GEO_PREPS:
            score += 3.0
        elif last in NON_GEO_TRIGGERS:
            score -= 2.0

    # Check wider window
    for ct in context_tokens[:-1]:
        if ct in GEO_PREPS:
            score += 1.0
        if ct in NON_GEO_TRIGGERS:
            score -= 1.0

    # Length bonus (more words = more specific)
    words_in_span = len(span_text.split())
    score += 0.5 * words_in_span

    # Penalty for bare "România"
    if fold(span_text) in {"romania", "romaniei"}:
        score -= 3.0

    # Penalty for very short single tokens that are likely not places
    if words_in_span == 1 and len(span_text) <= 3:
        score -= 1.0

    # Bonus if span folds to a known county / city
    if fold(span_text) in _COUNTY_CANON or fold(span_text) in _CITY_TO_COUNTY:
        score += 2.0

    return score


# =====================================================================
# 5.  Main NLP extractor
# =====================================================================

# Minimum score to accept a span as a location
_MIN_SCORE = 2.5

def extract_location_nlp(
    title: Optional[str],
    text: Optional[str],
    min_score: float = _MIN_SCORE,
) -> Tuple[Optional[str], Optional[str], float]:
    """
    NLP extraction.

    Returns (location_raw, county, confidence_score).
    location_raw is None if nothing passes the threshold.
    """
    # Process title first (higher weight), then text
    candidates: List[Tuple[str, float]] = []

    for field_text, field_weight in [(title, 1.5), (text, 1.0)]:
        if not field_text:
            continue
        tokens = tokenise(str(field_text))
        spans = extract_proper_noun_spans(tokens)
        for span_text, first_idx, last_idx, _ in spans:
            raw_score = score_span(span_text, first_idx, tokens)
            weighted = raw_score * field_weight
            if weighted >= min_score:
                candidates.append((span_text, weighted))

    if not candidates:
        return None, None, 0.0

    # Pick the highest-scoring candidate; break ties by span length
    candidates.sort(key=lambda x: (-x[1], -len(x[0])))
    best_span, best_score = candidates[0]

    county = resolve_county(best_span)
    return best_span, county, round(best_score, 3)


# =====================================================================
# 6.  Comparison logic
# =====================================================================

def _safe(v) -> Optional[str]:
    """Return string or None if NaN/None."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    return str(v)


def compare(
    gaz_loc, gaz_county,
    nlp_loc, nlp_county,
) -> str:
    gaz_loc    = _safe(gaz_loc)
    gaz_county = _safe(gaz_county)
    nlp_loc    = _safe(nlp_loc)
    nlp_county = _safe(nlp_county)
    """
    Return agreement category:
      BOTH_NONE      both methods found nothing
      GAZ_ONLY       gazetteer found something, NLP did not
      NLP_ONLY       NLP found something, gazetteer did not
      COUNTY_AGREE   both found something, counties match (locations may differ)
      FULL_AGREE     both found the same location string (folded)
      COUNTY_DISAGREE both found something but counties differ
    """
    has_gaz = gaz_loc is not None
    has_nlp = nlp_loc is not None

    if not has_gaz and not has_nlp:
        return "BOTH_NONE"
    if has_gaz and not has_nlp:
        return "GAZ_ONLY"
    if not has_gaz and has_nlp:
        return "NLP_ONLY"

    # Both found something
    if fold(gaz_loc) == fold(nlp_loc):
        return "FULL_AGREE"
    if gaz_county and nlp_county and fold(str(gaz_county)) == fold(str(nlp_county)):
        return "COUNTY_AGREE"
    return "COUNTY_DISAGREE"


# =====================================================================
# 7.  Pipeline
# =====================================================================

def run(input_path: str, outdir: str, min_score: float = _MIN_SCORE) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────
    df = pd.read_csv(input_path, encoding="utf-8-sig")
    print(f"[INFO] Loaded {len(df)} records.")

    for col in ("title", "text", "location_raw", "county"):
        if col not in df.columns:
            df[col] = None

    # ── Run NLP extractor ──────────────────────────────────────────────
    print("[INFO] Running NLP extraction …")
    nlp_results = df.apply(
        lambda r: extract_location_nlp(
            str(r.get("title") or ""),
            str(r.get("text") or ""),
            min_score=min_score,
        ),
        axis=1,
        result_type="expand",
    )
    nlp_results.columns = ["nlp_location", "nlp_county", "nlp_score"]
    df = pd.concat([df, nlp_results], axis=1)

    # Rename gazetteer columns for clarity
    df = df.rename(columns={
        "location_raw": "gaz_location",
        "county":       "gaz_county",
    })

    # ── Agreement classification ───────────────────────────────────────
    df["agreement"] = df.apply(
        lambda r: compare(
            r["gaz_location"], r["gaz_county"],
            r["nlp_location"], r["nlp_county"],
        ),
        axis=1,
    )

    # ── Save comparison CSV ─────────────────────────────────────────────
    comp_cols = [
        "source_file", "date_iso", "year", "title",
        "gaz_location", "gaz_county",
        "nlp_location", "nlp_county", "nlp_score",
        "agreement",
    ]
    comp_cols = [c for c in comp_cols if c in df.columns]
    df[comp_cols].to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")

    # Save full enriched file
    df.to_csv(out / "nlp_results.csv", index=False, encoding="utf-8-sig")

    # ── Agreement statistics ────────────────────────────────────────────
    n = len(df)
    ag_counts = df["agreement"].value_counts()

    gaz_found  = df["gaz_location"].notna().sum()
    nlp_found  = df["nlp_location"].notna().sum()
    both_found = (df["gaz_location"].notna() & df["nlp_location"].notna()).sum()

    full_agree    = ag_counts.get("FULL_AGREE",     0)
    county_agree  = ag_counts.get("COUNTY_AGREE",   0)
    gaz_only      = ag_counts.get("GAZ_ONLY",        0)
    nlp_only      = ag_counts.get("NLP_ONLY",        0)
    disagree      = ag_counts.get("COUNTY_DISAGREE", 0)
    both_none     = ag_counts.get("BOTH_NONE",       0)

    # When both found something, agreement rate
    both_total = full_agree + county_agree + disagree
    county_agree_rate = (full_agree + county_agree) / both_total if both_total else 0

    # NLP-unique toponyms (not in gazetteer)
    nlp_unique = df[df["agreement"] == "NLP_ONLY"]["nlp_location"].dropna()
    nlp_unique_counts = nlp_unique.value_counts()

    # Precision proxy: fraction of NLP finds that match gazetteer county
    precision_proxy = county_agree_rate

    lines = [
        "=" * 60,
        "  LOCATION EXTRACTION COMPARISON REPORT",
        "=" * 60,
        f"  Total records                        : {n}",
        "",
        "  COVERAGE",
        f"  Gazetteer found location             : {gaz_found:4d}  ({gaz_found/n*100:.1f}%)",
        f"  NLP found location                   : {nlp_found:4d}  ({nlp_found/n*100:.1f}%)",
        f"  Both methods found location          : {both_found:4d}  ({both_found/n*100:.1f}%)",
        f"  Neither method found location        : {both_none:4d}  ({both_none/n*100:.1f}%)",
        "",
        "  AGREEMENT (when both found something)",
        f"  Exact location match (FULL_AGREE)    : {full_agree:4d}",
        f"  County-level match   (COUNTY_AGREE)  : {county_agree:4d}",
        f"  County mismatch      (DISAGREE)      : {disagree:4d}",
        f"  County-level agreement rate          : {county_agree_rate*100:.1f}%",
        "",
        "  UNIQUE FINDS",
        f"  Gazetteer only                       : {gaz_only:4d}",
        f"  NLP only                             : {nlp_only:4d}",
        "",
        "  TOP 20 NLP-ONLY EXTRACTIONS (not found by gazetteer)",
        "  (these are new toponyms the NLP found that the gazetteer missed)",
    ]
    for loc, cnt in nlp_unique_counts.head(20).items():
        lines.append(f"    {cnt:3d}x  {loc}")

    lines += [
        "",
        "  NLP SCORE DISTRIBUTION (located records)",
        f"  Mean score   : {df.loc[df['nlp_location'].notna(), 'nlp_score'].mean():.2f}",
        f"  Median score : {df.loc[df['nlp_location'].notna(), 'nlp_score'].median():.2f}",
        f"  Min score    : {df.loc[df['nlp_location'].notna(), 'nlp_score'].min():.2f}",
        f"  Max score    : {df.loc[df['nlp_location'].notna(), 'nlp_score'].max():.2f}",
        "=" * 60,
    ]
    report = "\n".join(lines)
    print(report)
    (out / "comparison_summary.txt").write_text(report, encoding="utf-8")

    # ── Disagreement sample ─────────────────────────────────────────────
    dis_mask = df["agreement"].isin(["COUNTY_DISAGREE", "GAZ_ONLY", "NLP_ONLY"])
    df[dis_mask][comp_cols].to_csv(
        out / "disagreement_sample.csv", index=False, encoding="utf-8-sig"
    )

    # ── Per-year comparison ─────────────────────────────────────────────
    if "year" in df.columns:
        yr_df = df.dropna(subset=["year"]).copy()
        yr_df["year"] = yr_df["year"].astype(int)
        yr_comp = yr_df.groupby("year").agg(
            n_records        = ("year",         "count"),
            gaz_found        = ("gaz_location", lambda s: s.notna().sum()),
            nlp_found        = ("nlp_location", lambda s: s.notna().sum()),
            full_agree       = ("agreement",    lambda s: (s == "FULL_AGREE").sum()),
            county_agree     = ("agreement",    lambda s: (s == "COUNTY_AGREE").sum()),
            disagree         = ("agreement",    lambda s: (s == "COUNTY_DISAGREE").sum()),
        ).reset_index()
        yr_comp["gaz_coverage_pct"] = (yr_comp["gaz_found"] / yr_comp["n_records"] * 100).round(1)
        yr_comp["nlp_coverage_pct"] = (yr_comp["nlp_found"] / yr_comp["n_records"] * 100).round(1)
        yr_comp.to_csv(out / "per_year_comparison.csv", index=False, encoding="utf-8-sig")

    print(f"\n[DONE] Outputs written to: {out.resolve()}")
    for f in sorted(out.iterdir()):
        print(f"       {f.name}")


# =====================================================================
# 8.  CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="NLP-based location extractor + gazetteer comparison.",
    )
    parser.add_argument(
        "--input", default="protests_with_location.csv",
        help="CSV file produced by extract_location_year.py",
    )
    parser.add_argument(
        "--outdir", default="output_nlp_comparison",
        help="Output directory",
    )
    parser.add_argument(
        "--min_score", type=float, default=_MIN_SCORE,
        help=f"Minimum NLP confidence score (default: {_MIN_SCORE})",
    )
    args = parser.parse_args()
    run(args.input, args.outdir, min_score=args.min_score)


if __name__ == "__main__":
    main()
