#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_location_year.py
========================
Simple extraction pipeline.

Goals:
  1. Load the existing proteste.xlsx
  2. Extract city / locality OR county for each protest record
  3. Count protests per year
  4. Output enriched CSV + two summary CSVs (per-year, per-location)

Strategy
--------
Location extraction is done entirely with a Romanian gazetteer (no GPU, no
heavy models required).  We search title first, then text, for the longest
matching place name.  Priority order:

  city/town/commune  >  county seat  >  county name

Diacritics are normalised before matching so "Brasov" also matches "Brașov".

Inputs
------
  --input       Path to proteste.xlsx (default: proteste.xlsx)
  --outdir      Output folder          (default: output_location)

Outputs
-------
  protests_with_location.csv   – original data + location_raw, location_type,
                                  county, year columns
  summary_per_year.csv         – year | n_protests
  summary_per_location.csv     – location_raw | location_type | county |
                                  n_protests | years (comma-sep)

Usage
-----
  python extract_location_year.py --input proteste.xlsx --outdir output_location
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# =====================================================================
# 1.  Romanian gazetteer
# =====================================================================

# Each entry: (display_name, county, type)
# type: "city" | "commune" | "county"
#
# Diacritic variants are handled at match-time via fold_diacritics().

_RAW_GAZETTEER: List[Tuple[str, str, str]] = [
    # ── Major cities (county seats + large towns) ──────────────────────
    ("București",           "Ilfov/București",  "city"),
    ("Cluj-Napoca",         "Cluj",             "city"),
    ("Timișoara",           "Timiș",            "city"),
    ("Iași",                "Iași",             "city"),
    ("Constanța",           "Constanța",        "city"),
    ("Craiova",             "Dolj",             "city"),
    ("Brașov",              "Brașov",           "city"),
    ("Galați",              "Galați",           "city"),
    ("Ploiești",            "Prahova",          "city"),
    ("Oradea",              "Bihor",            "city"),
    ("Brăila",              "Brăila",           "city"),
    ("Arad",                "Arad",             "city"),
    ("Pitești",             "Argeș",            "city"),
    ("Sibiu",               "Sibiu",            "city"),
    ("Bacău",               "Bacău",            "city"),
    ("Târgu Mureș",         "Mureș",            "city"),
    ("Baia Mare",           "Maramureș",        "city"),
    ("Buzău",               "Buzău",            "city"),
    ("Botoșani",            "Botoșani",         "city"),
    ("Satu Mare",           "Satu Mare",        "city"),
    ("Râmnicu Vâlcea",      "Vâlcea",           "city"),
    ("Drobeta-Turnu Severin","Mehedinți",       "city"),
    ("Turnu Severin",       "Mehedinți",        "city"),
    ("Suceava",             "Suceava",          "city"),
    ("Piatra Neamț",        "Neamț",            "city"),
    ("Deva",                "Hunedoara",        "city"),
    ("Focșani",             "Vrancea",          "city"),
    ("Bistrița",            "Bistrița-Năsăud",  "city"),
    ("Tulcea",              "Tulcea",           "city"),
    ("Reșița",              "Caraș-Severin",    "city"),
    ("Zalău",               "Sălaj",            "city"),
    ("Alexandria",          "Teleorman",        "city"),
    ("Slobozia",            "Ialomița",         "city"),
    ("Giurgiu",             "Giurgiu",          "city"),
    ("Târgoviște",          "Dâmbovița",        "city"),
    ("Alba Iulia",          "Alba",             "city"),
    ("Sfântu Gheorghe",     "Covasna",          "city"),
    ("Miercurea Ciuc",      "Harghita",         "city"),
    ("Târgu Jiu",           "Gorj",             "city"),
    ("Călărași",            "Călărași",         "city"),
    ("Dej",                 "Cluj",             "city"),
    ("Turda",               "Cluj",             "city"),
    ("Mediaș",              "Sibiu",            "city"),
    ("Sighișoara",          "Mureș",            "city"),
    ("Reghin",              "Mureș",            "city"),
    ("Odorheiu Secuiesc",   "Harghita",         "city"),
    ("Gheorgheni",          "Harghita",         "city"),
    ("Toplița",             "Harghita",         "city"),
    ("Blaj",                "Alba",             "city"),
    ("Sebeș",               "Alba",             "city"),
    ("Câmpulung",           "Argeș",            "city"),
    ("Curtea de Argeș",     "Argeș",            "city"),
    ("Moreni",              "Dâmbovița",        "city"),
    ("Câmpina",             "Prahova",          "city"),
    ("Sinaia",              "Prahova",          "city"),
    ("Azuga",               "Prahova",          "city"),
    ("Bușteni",             "Prahova",          "city"),
    ("Predeal",             "Brașov",           "city"),
    ("Râșnov",              "Brașov",           "city"),
    ("Codlea",              "Brașov",           "city"),
    ("Zărnești",            "Brașov",           "city"),
    ("Săcele",              "Brașov",           "city"),
    ("Lupeni",              "Hunedoara",        "city"),
    ("Vulcan",              "Hunedoara",        "city"),
    ("Petroșani",           "Hunedoara",        "city"),
    ("Orăștie",             "Hunedoara",        "city"),
    ("Hunedoara",           "Hunedoara",        "city"),
    ("Orșova",              "Mehedinți",        "city"),
    ("Mangalia",            "Constanța",        "city"),
    ("Medgidia",            "Constanța",        "city"),
    ("Năvodari",            "Constanța",        "city"),
    ("Cernavodă",           "Constanța",        "city"),
    ("Fetești",             "Ialomița",         "city"),
    ("Oltenița",            "Călărași",         "city"),
    ("Roșiorii de Vede",    "Teleorman",        "city"),
    ("Turnu Măgurele",      "Teleorman",        "city"),
    ("Zimnicea",            "Teleorman",        "city"),
    ("Caracal",             "Olt",              "city"),
    ("Balș",                "Olt",              "city"),
    ("Slatina",             "Olt",              "city"),
    ("Râmnicu Sărat",       "Buzău",            "city"),
    ("Focșani",             "Vrancea",          "city"),
    ("Adjud",               "Vrancea",          "city"),
    ("Moinești",            "Bacău",            "city"),
    ("Onești",              "Bacău",            "city"),
    ("Comănești",           "Bacău",            "city"),
    ("Roman",               "Neamț",            "city"),
    ("Târgu Neamț",         "Neamț",            "city"),
    ("Câmpulung Moldovenesc","Suceava",         "city"),
    ("Gura Humorului",      "Suceava",          "city"),
    ("Fălticeni",           "Suceava",          "city"),
    ("Vatra Dornei",        "Suceava",          "city"),
    ("Rădăuți",             "Suceava",          "city"),
    ("Siret",               "Suceava",          "city"),
    ("Dorohoi",             "Botoșani",         "city"),
    ("Darabani",            "Botoșani",         "city"),
    ("Huși",                "Vaslui",           "city"),
    ("Bârlad",              "Vaslui",           "city"),
    ("Vaslui",              "Vaslui",           "city"),
    ("Tecuci",              "Galați",           "city"),
    ("Târgu Bujor",         "Galați",           "city"),
    # ── Forest-protest-relevant communes/areas ─────────────────────────
    ("Putna",               "Suceava",          "commune"),
    ("Moldovița",           "Suceava",          "commune"),
    ("Fundu Moldovei",      "Suceava",          "commune"),
    ("Pojorâta",            "Suceava",          "commune"),
    ("Cacica",              "Suceava",          "commune"),
    ("Voronet",             "Suceava",          "commune"),
    ("Breaza",              "Prahova",          "commune"),
    ("Azuga",               "Prahova",          "commune"),
    ("Comarnic",            "Prahova",          "commune"),
    ("Vălenii de Munte",    "Prahova",          "commune"),
    ("Nucet",               "Bihor",            "commune"),
    ("Stâna de Vale",       "Bihor",            "commune"),
    ("Retezat",             "Hunedoara",        "commune"),
    ("Bran",                "Brașov",           "commune"),
    ("Moeciu",              "Brașov",           "commune"),
    ("Fundata",             "Brașov",           "commune"),
    ("Poiana Brasov",       "Brașov",           "commune"),
    ("Poiana Brașov",       "Brașov",           "commune"),
    ("Borșa",               "Maramureș",        "commune"),
    ("Vișeu de Sus",        "Maramureș",        "commune"),
    ("Vișeu de Jos",        "Maramureș",        "commune"),
    ("Moisei",              "Maramureș",        "commune"),
    ("Câmpulung la Tisa",   "Maramureș",        "commune"),
    ("Cavnic",              "Maramureș",        "commune"),
    ("Ocna Șugatag",        "Maramureș",        "commune"),
    ("Apuseni",             "Cluj",             "commune"),
    ("Beliș",               "Cluj",             "commune"),
    ("Mărișel",             "Cluj",             "commune"),
    ("Gilău",               "Cluj",             "commune"),
    ("Huedin",              "Cluj",             "commune"),
    ("Beliș",               "Cluj",             "commune"),
    ("Buziaș",              "Timiș",            "commune"),
    ("Bocșa",               "Caraș-Severin",    "commune"),
    ("Anina",               "Caraș-Severin",    "commune"),
    ("Oravița",             "Caraș-Severin",    "commune"),
    ("Moldova Nouă",        "Caraș-Severin",    "commune"),
    ("Băile Herculane",     "Caraș-Severin",    "commune"),
    ("Plopeni",             "Prahova",          "commune"),
    ("Florești",            "Cluj",             "commune"),
    ("Baciu",               "Cluj",             "commune"),
    ("Chinteni",            "Cluj",             "commune"),
    ("Feleacu",             "Cluj",             "commune"),
    ("Ciurila",             "Cluj",             "commune"),
    ("Cugir",               "Alba",             "commune"),
    ("Câmpeni",             "Alba",             "commune"),
    ("Arieșeni",            "Alba",             "commune"),
    ("Bistra",              "Alba",             "commune"),
    ("Scărișoara",          "Alba",             "commune"),
    ("Rimetea",             "Alba",             "commune"),
    ("Bucium",              "Alba",             "commune"),
    ("Sohodol",             "Alba",             "commune"),
    ("Vidra",               "Alba",             "commune"),
    ("Avram Iancu",         "Alba",             "commune"),
    ("Brezoi",              "Vâlcea",           "commune"),
    ("Voineasa",            "Vâlcea",           "commune"),
    ("Malaia",              "Vâlcea",           "commune"),
    ("Câineni",             "Vâlcea",           "commune"),
    ("Lotru",               "Vâlcea",           "commune"),
    ("Cozia",               "Vâlcea",           "commune"),
    ("Băbeni",              "Vâlcea",           "commune"),
    ("Horezu",              "Vâlcea",           "commune"),
    ("Berbești",            "Vâlcea",           "commune"),
    ("Gheorgheni",          "Harghita",         "commune"),
    ("Borsec",              "Harghita",         "commune"),
    ("Băile Tușnad",        "Harghita",         "commune"),
    ("Lacu Roșu",           "Harghita",         "commune"),
    ("Băile Harghita",      "Harghita",         "commune"),
    ("Covasna",             "Covasna",          "city"),
    ("Întorsura Buzăului",  "Covasna",          "commune"),
    ("Bretcu",              "Covasna",          "commune"),
    ("Turia",               "Covasna",          "commune"),
    ("Tarcău",              "Neamț",            "commune"),
    ("Bicaz",               "Neamț",            "city"),
    ("Ceahlău",             "Neamț",            "commune"),
    ("Broșteni",            "Suceava",          "commune"),
    ("Panaci",              "Suceava",          "commune"),
    ("Crucea",              "Suceava",          "commune"),
    ("Ilva Mare",           "Bistrița-Năsăud",  "commune"),
    ("Ilva Mică",           "Bistrița-Năsăud",  "commune"),
    ("Năsăud",              "Bistrița-Năsăud",  "city"),
    ("Reghin",              "Mureș",            "city"),
    ("Toplița",             "Harghita",         "city"),
    ("Sângeorz-Băi",        "Bistrița-Năsăud",  "commune"),
    ("Prundu Bârgăului",    "Bistrița-Năsăud",  "commune"),
    ("Josenii Bârgăului",   "Bistrița-Năsăud",  "commune"),
    ("Tiha Bârgăului",      "Bistrița-Năsăud",  "commune"),
    ("Colibiță",            "Bistrița-Năsăud",  "commune"),
    ("Bistrita",            "Bistrița-Năsăud",  "city"),
    # ── Parks / protected areas / forests (treated as locations) ───────
    ("Parcul Național Retezat",      "Hunedoara",   "commune"),
    ("Parcul Național Apuseni",      "Cluj",        "commune"),
    ("Parcul Național Ceahlău",      "Neamț",       "commune"),
    ("Parcul Național Cozia",        "Vâlcea",      "commune"),
    ("Parcul Natural Bucegi",        "Prahova",     "commune"),
    ("Bucegi",                       "Prahova",     "commune"),
    ("Fagaras",                      "Brașov",      "commune"),
    ("Făgăraș",                      "Brașov",      "city"),
    ("Munții Apuseni",               "Alba",        "commune"),
    ("Apuseni",                      "Alba",        "commune"),
    # ── Counties (fallback) ─────────────────────────────────────────────
    ("Alba",                "Alba",             "county"),
    ("Arad",                "Arad",             "county"),
    ("Argeș",               "Argeș",            "county"),
    ("Bacău",               "Bacău",            "county"),
    ("Bihor",               "Bihor",            "county"),
    ("Bistrița-Năsăud",     "Bistrița-Năsăud",  "county"),
    ("Bistrita-Nasaud",     "Bistrița-Năsăud",  "county"),
    ("Botoșani",            "Botoșani",         "county"),
    ("Brăila",              "Brăila",           "county"),
    ("Brașov",              "Brașov",           "county"),
    ("Brasov",              "Brașov",           "county"),
    ("Buzău",               "Buzău",            "county"),
    ("Călărași",            "Călărași",         "county"),
    ("Caraș-Severin",       "Caraș-Severin",    "county"),
    ("Cluj",                "Cluj",             "county"),
    ("Constanța",           "Constanța",        "county"),
    ("Covasna",             "Covasna",          "county"),
    ("Dâmbovița",           "Dâmbovița",        "county"),
    ("Dolj",                "Dolj",             "county"),
    ("Galați",              "Galați",           "county"),
    ("Giurgiu",             "Giurgiu",          "county"),
    ("Gorj",                "Gorj",             "county"),
    ("Harghita",            "Harghita",         "county"),
    ("Hunedoara",           "Hunedoara",        "county"),
    ("Ialomița",            "Ialomița",         "county"),
    ("Iași",                "Iași",             "county"),
    ("Ilfov",               "Ilfov/București",  "county"),
    ("Maramureș",           "Maramureș",        "county"),
    ("Mehedinți",           "Mehedinți",        "county"),
    ("Mureș",               "Mureș",            "county"),
    ("Neamț",               "Neamț",            "county"),
    ("Olt",                 "Olt",              "county"),
    ("Prahova",             "Prahova",          "county"),
    ("Sălaj",               "Sălaj",            "county"),
    ("Satu Mare",           "Satu Mare",        "county"),
    ("Sibiu",               "Sibiu",            "county"),
    ("Suceava",             "Suceava",          "county"),
    ("Teleorman",           "Teleorman",        "county"),
    ("Timiș",               "Timiș",            "county"),
    ("Timis",               "Timiș",            "county"),
    ("Tulcea",              "Tulcea",           "county"),
    ("Vaslui",              "Vaslui",           "county"),
    ("Vâlcea",              "Vâlcea",           "county"),
    ("Valcea",              "Vâlcea",           "county"),
    ("Vrancea",             "Vrancea",          "county"),
    ("jud. Alba",           "Alba",             "county"),
    ("jud. Arad",           "Arad",             "county"),
    ("jud. Suceava",        "Suceava",          "county"),
    ("jud. Cluj",           "Cluj",             "county"),
    ("jud. Brașov",         "Brașov",           "county"),
    ("jud. Harghita",       "Harghita",         "county"),
    ("jud. Covasna",        "Covasna",          "county"),
    ("jud. Neamț",          "Neamț",            "county"),
    ("jud. Maramureș",      "Maramureș",        "county"),
    ("jud. Bistrița-Năsăud","Bistrița-Năsăud",  "county"),
    ("jud. Hunedoara",      "Hunedoara",        "county"),
    ("jud. Vâlcea",         "Vâlcea",           "county"),
    ("jud. Mureș",          "Mureș",            "county"),
    ("jud. Gorj",           "Gorj",             "county"),
    ("jud. Caraș-Severin",  "Caraș-Severin",    "county"),
    ("jud. Bacău",          "Bacău",            "county"),
    ("jud. Sibiu",          "Sibiu",            "county"),
    ("jud. Argeș",          "Argeș",            "county"),
    ("jud. Prahova",        "Prahova",          "county"),
    ("jud. Dâmbovița",      "Dâmbovița",        "county"),
    ("jud. Buzău",          "Buzău",            "county"),
    ("jud. Vaslui",         "Vaslui",           "county"),
    ("jud. Iași",           "Iași",             "county"),
    ("jud. Galați",         "Galați",           "county"),
    ("jud. Tulcea",         "Tulcea",           "county"),
    ("jud. Vrancea",        "Vrancea",          "county"),
    ("jud. Olt",            "Olt",              "county"),
    ("jud. Dolj",           "Dolj",             "county"),
    ("jud. Timiș",          "Timiș",            "county"),
    ("jud. Bihor",          "Bihor",            "county"),
    ("jud. Satu Mare",      "Satu Mare",        "county"),
    ("jud. Mehedinți",      "Mehedinți",        "county"),
    ("jud. Teleorman",      "Teleorman",        "county"),
    ("jud. Constanța",      "Constanța",        "county"),
    ("jud. Ilfov",          "Ilfov/București",  "county"),
    ("jud. Călărași",       "Călărași",         "county"),
    ("jud. Giurgiu",        "Giurgiu",          "county"),
    ("jud. Sălaj",          "Sălaj",            "county"),
    ("jud. Ialomița",       "Ialomița",         "county"),
    ("jud. Botoșani",       "Botoșani",         "county"),
    ("jud. Brăila",         "Brăila",           "county"),
    ("jud. Gorj",           "Gorj",             "county"),
    ("jud. Dâmbovița",      "Dâmbovița",        "county"),
    ("jud. Buzău",          "Buzău",            "county"),
    ("județul Alba",        "Alba",             "county"),
    ("județul Suceava",     "Suceava",          "county"),
    ("județul Cluj",        "Cluj",             "county"),
    ("județul Brașov",      "Brașov",           "county"),
    ("județul Harghita",    "Harghita",         "county"),
    ("județul Covasna",     "Covasna",          "county"),
    ("județul Neamț",       "Neamț",            "county"),
    ("județul Maramureș",   "Maramureș",        "county"),
]

# =====================================================================
# 2.  Gazetteer compilation
# =====================================================================

_TYPE_PRIORITY = {"city": 0, "commune": 1, "county": 2}


def _fold(s: str) -> str:
    """Remove combining diacritics → ASCII-ish, lowercase."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", s.lower())
        if not unicodedata.combining(ch)
    )


def _build_gazetteer(raw: List[Tuple[str, str, str]]):
    """
    Returns a sorted list of (folded_name, display_name, county, type_).
    Sorted longest-first so greedy matching always picks the longest name.
    """
    seen: Dict[str, Tuple[str, str, str]] = {}
    for display, county, type_ in raw:
        key = _fold(display)
        # keep only the highest-priority (lowest type number) entry per key
        if key not in seen:
            seen[key] = (display, county, type_)
        else:
            existing_type = seen[key][2]
            if _TYPE_PRIORITY.get(type_, 9) < _TYPE_PRIORITY.get(existing_type, 9):
                seen[key] = (display, county, type_)

    entries = [
        (folded, disp, county, type_)
        for folded, (disp, county, type_) in seen.items()
    ]
    # longest name first (greedy match)
    entries.sort(key=lambda x: -len(x[0]))
    return entries


GAZETTEER = _build_gazetteer(_RAW_GAZETTEER)


# Pre-compile word-boundary patterns for every entry
# (match whole word or hyphenated token boundary)
_WORD_BOUNDARY = re.compile(r"[\s,;:\(\)\[\]\.\!\?\"'\/\\–—\-]")

def _build_patterns(gazetteer):
    """Build (pattern, folded_name, display, county, type_) tuples."""
    result = []
    for folded, disp, county, type_ in gazetteer:
        # Escape for regex, then replace spaces with flexible whitespace
        pat_str = re.escape(folded).replace(r"\ ", r"\s+")
        # Word boundaries: start/end of string OR non-alpha character
        pat = re.compile(r"(?<![a-zăâîșț])" + pat_str + r"(?![a-zăâîșț])",
                          re.IGNORECASE | re.UNICODE)
        result.append((pat, folded, disp, county, type_))
    return result


PATTERNS = _build_patterns(GAZETTEER)


# =====================================================================
# 3.  Location extraction
# =====================================================================

def extract_location(
    title: Optional[str],
    text: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Search title (priority) then text for the longest / best place name.

    Returns
    -------
    (location_raw, location_type, county)
    All None if nothing found.
    """
    combined_title = _fold(str(title or ""))
    combined_text  = _fold(str(text  or ""))

    best_title: Optional[Tuple[str, str, str, str, int]] = None  # (folded, disp, county, type_, len)
    best_text:  Optional[Tuple[str, str, str, str, int]] = None

    for pat, folded, disp, county, type_ in PATTERNS:
        # Search title first
        if best_title is None or _TYPE_PRIORITY.get(type_, 9) < _TYPE_PRIORITY.get(best_title[3], 9) or len(folded) > best_title[4]:
            if pat.search(combined_title):
                if best_title is None or len(folded) > best_title[4] or _TYPE_PRIORITY.get(type_, 9) < _TYPE_PRIORITY.get(best_title[3], 9):
                    best_title = (folded, disp, county, type_, len(folded))

        # Search text
        if best_text is None or len(folded) > best_text[4] or _TYPE_PRIORITY.get(type_, 9) < _TYPE_PRIORITY.get(best_text[3], 9):
            if pat.search(combined_text):
                if best_text is None or len(folded) > best_text[4] or _TYPE_PRIORITY.get(type_, 9) < _TYPE_PRIORITY.get(best_text[3], 9):
                    best_text = (folded, disp, county, type_, len(folded))

    # Title result takes precedence; fall back to text
    best = best_title if best_title is not None else best_text

    if best is None:
        return None, None, None

    _, disp, county, type_, _ = best
    return disp, type_, county


# =====================================================================
# 4.  Year extraction
# =====================================================================

def extract_year(date_iso: object) -> Optional[int]:
    """Parse YYYY-MM-DD → year int, or return None."""
    try:
        s = str(date_iso or "").strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
            return int(s[:4])
    except Exception:
        pass
    return None


# =====================================================================
# 5.  Main pipeline
# =====================================================================

def run(input_path: str, outdir: str) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────
    inp = Path(input_path)
    print(f"[INFO] Loading {inp} …")

    if inp.suffix.lower() == ".xlsx":
        df = pd.read_excel(inp)
    elif inp.suffix.lower() in {".csv"}:
        df = pd.read_csv(inp, encoding="utf-8-sig")
    elif inp.suffix.lower() == ".jsonl":
        df = pd.read_json(inp, lines=True)
    else:
        raise ValueError(f"Unsupported file format: {inp.suffix}")

    print(f"[INFO] Loaded {len(df)} records.  Columns: {list(df.columns)}")

    # Ensure expected columns exist (with graceful fallbacks)
    for col in ("title", "text", "date_iso"):
        if col not in df.columns:
            df[col] = None
            print(f"[WARN] Column '{col}' not found — using empty values.")

    # ── Extract year ────────────────────────────────────────────────────
    df["year"] = df["date_iso"].apply(extract_year)

    # ── Extract location ────────────────────────────────────────────────
    print("[INFO] Extracting locations …")
    results = df.apply(
        lambda r: extract_location(r.get("title"), r.get("text")),
        axis=1,
        result_type="expand",
    )
    results.columns = ["location_raw", "location_type", "county"]
    df = pd.concat([df, results], axis=1)

    n_located = df["location_raw"].notna().sum()
    print(
        f"[INFO] Location found for {n_located}/{len(df)} records "
        f"({n_located / len(df) * 100:.1f}%)"
    )

    # ── Summary: protests per year ──────────────────────────────────────
    year_counts = (
        df.groupby("year", dropna=False)
        .size()
        .reset_index(name="n_protests")
        .sort_values("year")
    )
    year_counts["year"] = year_counts["year"].astype("Int64")

    # ── Summary: protests per location ─────────────────────────────────
    loc_agg = (
        df[df["location_raw"].notna()]
        .groupby(["location_raw", "location_type", "county"], dropna=False)
        .agg(
            n_protests=("location_raw", "count"),
            years=("year", lambda s: ", ".join(
                sorted({str(int(y)) for y in s.dropna()})
            )),
        )
        .reset_index()
        .sort_values("n_protests", ascending=False)
    )

    # ── Save outputs ────────────────────────────────────────────────────
    enriched_path = out / "protests_with_location.csv"
    year_path     = out / "summary_per_year.csv"
    loc_path      = out / "summary_per_location.csv"

    df.to_csv(enriched_path, index=False, encoding="utf-8-sig")
    year_counts.to_csv(year_path, index=False, encoding="utf-8-sig")
    loc_agg.to_csv(loc_path, index=False, encoding="utf-8-sig")

    # ── Print quick stats ───────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  PROTESTS PER YEAR")
    print("=" * 55)
    print(year_counts.to_string(index=False))

    print("\n" + "=" * 55)
    print("  TOP 20 LOCATIONS")
    print("=" * 55)
    print(loc_agg.head(20).to_string(index=False))

    print("\n" + "=" * 55)
    print("  BY COUNTY (aggregated)")
    print("=" * 55)
    county_agg = (
        df[df["county"].notna()]
        .groupby("county")
        .size()
        .reset_index(name="n_protests")
        .sort_values("n_protests", ascending=False)
    )
    print(county_agg.to_string(index=False))

    county_path = out / "summary_per_county.csv"
    county_agg.to_csv(county_path, index=False, encoding="utf-8-sig")

    print("\n[DONE] Outputs written to:", out.resolve())
    print(f"       {enriched_path.name}")
    print(f"       {year_path.name}")
    print(f"       {loc_path.name}")
    print(f"       {county_path.name}")


# =====================================================================
# 6.  CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract Romanian city/county from protest records and count by year.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract_location_year.py --input proteste.xlsx --outdir output_location
  python extract_location_year.py --input proteste.csv  --outdir output_location
""",
    )
    parser.add_argument(
        "--input", default="proteste.xlsx",
        help="Path to the protests file (xlsx / csv / jsonl). Default: proteste.xlsx",
    )
    parser.add_argument(
        "--outdir", default="output_location",
        help="Directory for output files. Default: output_location",
    )
    args = parser.parse_args()
    run(args.input, args.outdir)


if __name__ == "__main__":
    main()