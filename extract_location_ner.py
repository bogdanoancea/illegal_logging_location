#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_location_ner.py
=============================================================
Transformer- and spaCy-based Named Entity Recognition (NER) location
extractor for Romanian protest records, with a full three-way comparison
against the gazetteer and rule-based NLP methods.

******
  1. Default transformer model used is stefan-it/romanian-bert-ner.
  2. Input file can be protests_with_location.csv (gazetteer only) OR
     the nlp_results.csv / comparison.csv from extract_location_nlp.py
     (gazetteer + rule-NLP).  Column name variants are handled automatically.
  3. Added a startup sanity-check that fires one test sentence through the
     transformer pipeline and warns if zero entities come back, so silent
     failures are caught immediately.

The script tries three NER backends in priority order and uses the best
one available on the current machine:

  Priority 1 — HuggingFace Transformer (BERT fine-tuned for Romanian NER)
               Requires: transformers, torch
               Default model: stefan-it/romanian-bert-ner
                 Labels: B-PER/I-PER, B-ORG/I-ORG, B-LOC/I-LOC
               Alternative:  Alegzander003/romanian-ner (CoNLL-based)

  Priority 2 — spaCy Romanian pipeline
               Requires: spacy, ro_core_news_lg (or _md, _sm)
               Labels: LOC, GPE, FAC

  Priority 3 — spaCy multilingual pipeline (xx_ent_wiki_sm)
               Requires: spacy, xx_ent_wiki_sm
               Fallback when no Romanian-specific model is installed.

INSTALLATION (run once):
  # Transformer backend (recommended):
  pip install transformers torch
  # spaCy Romanian (reliable alternative):
  pip install spacy
  python -m spacy download ro_core_news_lg   # best Romanian model (~560 MB)
  python -m spacy download ro_core_news_sm   # smaller (~15 MB)
  # Multilingual fallback:
  python -m spacy download xx_ent_wiki_sm

INPUTS:
  --input   Can be EITHER:
    (a) protests_with_location.csv  — output of extract_location_year.py
        (contains gazetteer results; rule-NLP columns will be absent)
    (b) nlp_results.csv or comparison.csv — output of extract_location_nlp.py
        (contains both gazetteer AND rule-NLP results → full 3-way comparison)

  For a full three-way comparison run extract_location_nlp.py first and
  pass its nlp_results.csv as input here.

OUTPUTS (written to --outdir):
  ner_results.csv          per-record NER predictions + backend used
  comparison3.csv          side-by-side: gazetteer | rule-NLP | NER
  comparison3_summary.txt  agreement statistics across all three methods
  per_year_comparison3.csv year-level coverage for all three methods

Usage:
  # Full three-way comparison (recommended):
  python extract_location_nlp.py --input protests_with_location.csv \\
      --outdir output_nlp
  python extract_location_ner_v2.py --input output_nlp/nlp_results.csv \\
      --outdir output_ner_comparison

  # Gazetteer vs NER only (no rule-NLP):
  python extract_location_ner.py --input protests_with_location.csv \\
      --outdir output_ner_comparison

  # Force a specific backend:
  python extract_location_ner_v2.py --backend spacy  --input ...
  python extract_location_ner_v2.py --backend transformer --input ...

  # Use a different transformer model:
  python extract_location_ner_v2.py \\
      --transformer_model Alegzander003/romanian-ner --input ...
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# =====================================================================
# 0.  Shared helpers  (same as extract_location_nlp.py)
# =====================================================================

def fold(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", s.lower())
        if not unicodedata.combining(ch)
    )

def _safe(v) -> Optional[str]:
    if v is None:
        return None
    try:
        import pandas as pd
        if pd.isna(v):
            return None
    except Exception:
        pass
    return str(v)

# =====================================================================
# 1.  County / city normalisation  (same lookup tables as rule-based NLP)
# =====================================================================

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
        ("Rădăuți", "Suceava"), ("Turda", "Cluj"),
        ("Retezat", "Hunedoara"), ("Sinaia", "Prahova"), ("Covasna", "Covasna"),
        ("Câmpina", "Prahova"), ("Predeal", "Brașov"), ("Codlea", "Brașov"),
        ("Zărnești", "Brașov"), ("Săcele", "Brașov"), ("Râșnov", "Brașov"),
        ("Mediaș", "Sibiu"), ("Sighișoara", "Mureș"), ("Reghin", "Mureș"),
        ("Toplița", "Harghita"), ("Borșa", "Maramureș"), ("Câmpeni", "Alba"),
        ("Blaj", "Alba"), ("Bicaz", "Neamț"), ("Năsăud", "Bistrița-Năsăud"),
        ("Făgăraș", "Brașov"), ("Petroșani", "Hunedoara"),
        ("Vulcan", "Hunedoara"), ("Lupeni", "Hunedoara"),
        ("Moinești", "Bacău"), ("Onești", "Bacău"), ("Bârlad", "Vaslui"),
        ("Vaslui", "Vaslui"), ("Adjud", "Vrancea"), ("Tecuci", "Galați"),
        ("Mangalia", "Constanța"), ("Medgidia", "Constanța"),
        ("Fetești", "Ialomița"), ("Comănești", "Bacău"), ("Caracal", "Olt"),
        ("Slatina", "Olt"), ("Drobeta-Turnu Severin", "Mehedinți"),
        ("Turnu Severin", "Mehedinți"), ("Orșova", "Mehedinți"),
        ("Azuga", "Prahova"), ("Câmpulung", "Argeș"), ("Curtea de Argeș", "Argeș"),
        ("Târgu Neamț", "Neamț"), ("Vișeu de Sus", "Maramureș"),
        ("Poiana Brașov", "Brașov"), ("Sangeorgiu de Mureș", "Mureș"),
        ("Sangeorgiu de Mures", "Mureș"), ("Sighetu Marmației", "Maramureș"),
        ("Sighet", "Maramureș"), ("Câmpulung Moldovenesc", "Suceava"),
        ("Gura Humorului", "Suceava"), ("Fălticeni", "Suceava"),
        ("Vatra Dornei", "Suceava"), ("Rădăuți", "Suceava"),
        ("Dorohoi", "Botoșani"), ("Huși", "Vaslui"),
        ("Târgu Bujor", "Galați"), ("Năvodari", "Constanța"),
        ("Cernavodă", "Constanța"), ("Oltenița", "Călărași"),
        ("Roșiorii de Vede", "Teleorman"), ("Turnu Măgurele", "Teleorman"),
        ("Băile Herculane", "Caraș-Severin"), ("Moldova Nouă", "Caraș-Severin"),
        ("Câmpeni", "Alba"), ("Arieșeni", "Alba"), ("Domogled", "Caraș-Severin"),
        ("Capitala", "Ilfov/București"), ("Capitală", "Ilfov/București"),
        ("Piața Universității", "Ilfov/București"),
        ("Piata Universitatii", "Ilfov/București"),
        ("Piața Victoriei", "Ilfov/București"),
        ("Piata Victoriei", "Ilfov/București"),
        ("Piața Unirii", "Cluj"),       # Cluj (most common context)
        ("Piata Unirii", "Cluj"),
        ("Piața Mare", "Sibiu"),
        ("Piata Mare", "Sibiu"),
        ("Piața Sfatului", "Brașov"),
        ("Piata Sfatului", "Brașov"),
        ("Piaţa Sfatului", "Brașov"),
    ]
}

# Non-geographic proper-noun blocklist (fold → True)
_BLOCKLIST: set = {fold(x) for x in [
    "România", "Romaniei", "Ministerul", "Ministerului", "Ministrul",
    "Minister", "Guvern", "Guvernul", "Guvernului", "Parlament",
    "Camera", "Senat", "Prefectura", "Primaria", "Primariei",
    "Romsilva", "Inspectorul", "Inspectoratul", "Garda", "Gărzilor",
    "Garzile", "Direcția", "Directia", "Directiei",
    "Facebook", "Google", "Internet", "YouTube",
    "WWF", "Greenpeace", "Declic", "FSC", "DNA", "IGPR",
    "Four Paws", "Maroon", "Austria", "Europa", "Ecuator",
    "Codul", "Programului", "Conform", "Potrivit",
    "Inspectorul Pădurii", "Inspectorul Padurii",
    "Garda Forestieră", "Garda Forestiera",
    "World Wildlife", "Agent Green",
]}


def resolve_county(span: str) -> Optional[str]:
    f = fold(span)
    # Exact county match
    if f in _COUNTY_CANON:
        return _COUNTY_CANON[f]
    # City-to-county lookup
    if f in _CITY_TO_COUNTY:
        return _CITY_TO_COUNTY[f]
    # Prefix/substring county match  (handles "jud. Suceava", "județul Cluj")
    for cf, cn in _COUNTY_CANON.items():
        if cf in f and len(cf) >= 4:
            return cn
    return None


def is_blocked(span: str) -> bool:
    f = fold(span)
    if f in _BLOCKLIST:
        return True
    for b in _BLOCKLIST:
        if b in f and len(b) >= 8:
            return True
    return False


# =====================================================================
# 2.  Backend A — HuggingFace Transformer NER
# =====================================================================

# Romanian NER models on HuggingFace that have a proper token-classification head
# (i.e. fine-tuned FOR NER, not base MLM models):
TRANSFORMER_MODELS = [
    "stefan-it/romanian-bert-ner",        # BERT fine-tuned on Romanian NER; labels B/I-LOC/ORG/PER/MISC
    "Alegzander003/romanian-ner",          # CoNLL-style Romanian NER
]


class TransformerNER:
    """
    Romanian NER via a fine-tuned BERT token-classification model.

    Default: stefan-it/romanian-bert-ner
    Labels:  B-LOC / I-LOC  (also catches B-GPE / I-GPE if present)

    The model must have a token-classification (NER) head.
    Base masked-language models (fill-mask) will NOT work here.
    """

    # All label variants across Romanian NER models (CoNLL + extended)
    LOC_LABELS = {
        "B-LOC", "I-LOC",
        "B-GPE", "I-GPE",
        "LOC",   "GPE",
        # Some models use full-word labels after aggregation
        "B-LOCATION", "I-LOCATION", "LOCATION",
    }

    def __init__(
        self,
        model_name: str = "stefan-it/romanian-bert-ner",
    ):
        from transformers import pipeline as hf_pipeline, AutoConfig

        # Verify the model has a token-classification head before downloading
        print(f"[NER] Checking model config: {model_name} …")
        try:
            cfg = AutoConfig.from_pretrained(model_name)
            if not hasattr(cfg, "id2label"):
                raise ValueError(
                    f"Model '{model_name}' has no id2label mapping. "
                    "It is likely a base MLM, not a NER model."
                )
            labels = set(cfg.id2label.values())
            has_loc = any("LOC" in l or "LOCATION" in l or "GPE" in l
                          for l in labels)
            if not has_loc:
                print(f"[WARN] Model labels {labels} contain no LOC/GPE labels. "
                      "Geographic extraction may fail.")
            else:
                print(f"[NER] Model labels: {sorted(labels)}")
        except Exception as e:
            print(f"[WARN] Could not verify model config: {e}")

        print(f"[NER] Loading transformer model: {model_name} …")
        self.ner = hf_pipeline(
            "ner",
            model=model_name,
            aggregation_strategy="simple",  # merge BPE subword tokens into spans
            device=-1,                       # CPU; use 0 for CUDA GPU
        )
        self.model_name = model_name

        # Sanity check: run a short Romanian sentence with a known location
        _test = "Protestul a avut loc la Cluj-Napoca."
        try:
            test_out = self.ner(_test)
            loc_ents = [e for e in test_out
                        if e.get("entity_group", e.get("entity", "")) in self.LOC_LABELS]
            if not loc_ents:
                print(
                    f"[WARN] Sanity check: no LOC entity found in test sentence "
                    f"'{_test}'. Raw output: {test_out}. "
                    "The model may not have a proper NER head for location extraction."
                )
            else:
                print(f"[NER] Sanity check passed: found {[e['word'] for e in loc_ents]}")
        except Exception as e:
            print(f"[WARN] Sanity check failed: {e}")

        print("[NER] Transformer model ready.")

    def extract(self, text: str) -> List[Tuple[str, float]]:
        """
        Returns list of (entity_string, score) for LOC/GPE entities.
        BERT has a 512-subword-token limit; we truncate by character count
        as an approximation (Romanian averages ~4 chars/token).
        """
        if not text or not text.strip():
            return []
        text_trunc = text[:2000]
        try:
            entities = self.ner(text_trunc)
        except Exception as e:
            print(f"[WARN] Transformer inference error: {e}")
            return []

        locs = []
        for ent in entities:
            label = ent.get("entity_group", ent.get("entity", ""))
            if label in self.LOC_LABELS:
                word = ent.get("word", "").strip()
                # Remove BPE artefacts (## prefix) left by some pipelines
                word = re.sub(r"^##", "", word).strip()
                score = float(ent.get("score", 0.0))
                if word and len(word) >= 2:
                    locs.append((word, score))
        return locs


# =====================================================================
# 3.  Backend B — spaCy Romanian NER
# =====================================================================

class SpacyNER:
    """
    Romanian NER via spaCy.

    Model priority:
      ro_core_news_lg  →  ro_core_news_md  →  ro_core_news_sm
      →  xx_ent_wiki_sm  (multilingual fallback)

    Geographic entity types used: LOC, GPE, FAC
    """

    GEO_LABELS = {"LOC", "GPE", "FAC"}

    def __init__(self, model: Optional[str] = None):
        import spacy

        candidates = (
            [model] if model else
            ["ro_core_news_lg", "ro_core_news_md",
             "ro_core_news_sm", "xx_ent_wiki_sm"]
        )
        self.nlp = None
        self.model_name = None
        for m in candidates:
            try:
                self.nlp = spacy.load(m, disable=["parser", "tagger", "lemmatizer"])
                self.model_name = m
                print(f"[NER] spaCy model loaded: {m}")
                break
            except OSError:
                continue

        if self.nlp is None:
            raise RuntimeError(
                "No spaCy model found.  Install one with:\n"
                "  python -m spacy download ro_core_news_lg\n"
                "  python -m spacy download ro_core_news_sm\n"
                "  python -m spacy download xx_ent_wiki_sm"
            )

    def extract(self, text: str) -> List[Tuple[str, float]]:
        """Returns list of (entity_string, 1.0) for LOC/GPE/FAC entities."""
        if not text or not text.strip():
            return []
        doc = self.nlp(text[:5000])   # spaCy handles longer text fine
        locs = []
        for ent in doc.ents:
            if ent.label_ in self.GEO_LABELS:
                locs.append((ent.text.strip(), 1.0))
        return locs


# =====================================================================
# 4.  Backend loader with graceful fallback
# =====================================================================

def load_backend(
    backend: Optional[str] = None,
    transformer_model: str = "stefan-it/romanian-bert-ner",
    spacy_model: Optional[str] = None,
):
    """
    Load the best available backend.
    Returns (backend_instance, backend_name_string).
    """
    order = (
        ["transformer", "spacy"] if backend is None
        else [backend]
    )

    for name in order:
        if name == "transformer":
            try:
                ner = TransformerNER(model_name=transformer_model)
                return ner, f"transformer:{transformer_model}"
            except Exception as e:
                print(f"[INFO] Transformer backend unavailable: {e}")
        elif name == "spacy":
            try:
                ner = SpacyNER(model=spacy_model)
                return ner, f"spacy:{ner.model_name}"
            except Exception as e:
                print(f"[INFO] spaCy backend unavailable: {e}")

    raise RuntimeError(
        "No NER backend could be loaded.\n\n"
        "Please install at least one of:\n\n"
        "  HuggingFace (recommended):\n"
        "    pip install transformers torch\n\n"
        "  spaCy Romanian:\n"
        "    pip install spacy\n"
        "    python -m spacy download ro_core_news_lg\n"
    )


# =====================================================================
# 5.  Per-record NER extraction
# =====================================================================

def extract_location_ner(
    title: Optional[str],
    text: Optional[str],
    ner_backend,
) -> Tuple[Optional[str], Optional[str], float, int]:
    """
    Run NER on title (priority) then text.
    Returns (location_raw, county, confidence, n_loc_entities_found).

    Selection strategy:
      1. Run NER on title; take first non-blocked LOC entity → high precision.
      2. If nothing in title, run NER on full text; take highest-scoring
         non-blocked LOC entity that can be county-resolved, otherwise take
         highest-scoring non-blocked entity.
      3. Apply county normalisation.
    """
    def _best(candidates: List[Tuple[str, float]]) -> Optional[Tuple[str, float]]:
        # Filter blocked entities
        filtered = [(e, s) for e, s in candidates if not is_blocked(e) and len(e) >= 2]
        if not filtered:
            return None
        # Prefer entities that resolve to a county
        resolvable = [(e, s) for e, s in filtered if resolve_county(e) is not None]
        if resolvable:
            return max(resolvable, key=lambda x: x[1])
        return max(filtered, key=lambda x: x[1])

    title_str = str(title or "").strip()
    text_str  = str(text  or "").strip()

    # Title pass
    title_locs = ner_backend.extract(title_str) if title_str else []
    best_title = _best(title_locs)

    if best_title is not None:
        span, score = best_title
        county = resolve_county(span)
        n_total = len(title_locs)
        return span, county, round(score, 4), n_total

    # Text pass
    text_locs = ner_backend.extract(text_str) if text_str else []
    best_text = _best(text_locs)

    if best_text is not None:
        span, score = best_text
        county = resolve_county(span)
        n_total = len(text_locs)
        return span, county, round(score, 4), n_total

    return None, None, 0.0, 0


# =====================================================================
# 6.  Agreement classification (extended to three methods)
# =====================================================================

def compare3(
    gaz_loc, gaz_county,
    nlp_loc, nlp_county,
    ner_loc, ner_county,
) -> str:
    """
    Three-way agreement label.
    ALL_AGREE         all three agree at county level
    GAZ_NER_AGREE     gazetteer and NER agree, rule-NLP differs/absent
    GAZ_NLP_AGREE     gazetteer and rule-NLP agree, NER differs/absent
    NLP_NER_AGREE     rule-NLP and NER agree, gazetteer differs/absent
    GAZ_ONLY          only gazetteer found something
    NER_ONLY          only NER found something
    NLP_ONLY          only rule-NLP found something
    ALL_NONE          no method found anything
    PARTIAL_DISAGREE  multiple found but counties differ
    """
    def county_eq(a, b):
        a, b = _safe(a), _safe(b)
        if not a or not b:
            return False
        return fold(a) == fold(b)

    has_gaz = _safe(gaz_county) is not None
    has_nlp = _safe(nlp_county) is not None
    has_ner = _safe(ner_county) is not None

    if not has_gaz and not has_nlp and not has_ner:
        return "ALL_NONE"
    if has_gaz and not has_nlp and not has_ner:
        return "GAZ_ONLY"
    if not has_gaz and has_nlp and not has_ner:
        return "NLP_ONLY"
    if not has_gaz and not has_nlp and has_ner:
        return "NER_ONLY"

    gaz_nlp = county_eq(gaz_county, nlp_county)
    gaz_ner = county_eq(gaz_county, ner_county)
    nlp_ner = county_eq(nlp_county, ner_county)

    if has_gaz and has_nlp and has_ner:
        if gaz_nlp and gaz_ner:
            return "ALL_AGREE"
        if gaz_ner and not gaz_nlp:
            return "GAZ_NER_AGREE"
        if gaz_nlp and not gaz_ner:
            return "GAZ_NLP_AGREE"
        if nlp_ner and not gaz_ner:
            return "NLP_NER_AGREE"
        return "PARTIAL_DISAGREE"

    if has_gaz and has_ner and not has_nlp:
        return "GAZ_NER_AGREE" if gaz_ner else "PARTIAL_DISAGREE"
    if has_gaz and has_nlp and not has_ner:
        return "GAZ_NLP_AGREE" if gaz_nlp else "PARTIAL_DISAGREE"
    if has_nlp and has_ner and not has_gaz:
        return "NLP_NER_AGREE" if nlp_ner else "PARTIAL_DISAGREE"

    return "PARTIAL_DISAGREE"


# =====================================================================
# 7.  Main pipeline
# =====================================================================

def run(
    input_path: str,
    outdir: str,
    backend: Optional[str],
    transformer_model: str,
    spacy_model: Optional[str],
) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────
    df = pd.read_csv(input_path, encoding="utf-8-sig")
    print(f"[INFO] Loaded {len(df)} records from {Path(input_path).name}")
    print(f"[INFO] Columns: {list(df.columns)}")

    # Normalise column names — three possible input files:
    #  (a) protests_with_location.csv  → location_raw / county
    #  (b) nlp_results.csv             → gaz_location / gaz_county /
    #                                    nlp_location / nlp_county
    #  (c) comparison.csv              → same as (b) but fewer columns
    if "gaz_location" not in df.columns:
        if "location_raw" in df.columns:
            df = df.rename(columns={"location_raw": "gaz_location"})
            print("[INFO] Renamed 'location_raw' → 'gaz_location'")
    if "gaz_county" not in df.columns:
        if "county" in df.columns:
            df = df.rename(columns={"county": "gaz_county"})
            print("[INFO] Renamed 'county' → 'gaz_county'")

    # Add absent columns as empty so downstream code is uniform
    for col in ("title", "text", "gaz_location", "gaz_county",
                "nlp_location", "nlp_county"):
        if col not in df.columns:
            df[col] = None
            if col.startswith("nlp_"):
                print(f"[INFO] Column '{col}' not found — "
                      "run extract_location_nlp.py first for full 3-way comparison.")

    has_nlp = df["nlp_location"].notna().any()
    print(f"[INFO] Rule-NLP results present: {has_nlp}")
    print(f"[INFO] Gazetteer results present: {df['gaz_location'].notna().any()}")

    # ── Load NER backend ───────────────────────────────────────────────
    ner, backend_name = load_backend(
        backend=backend,
        transformer_model=transformer_model,
        spacy_model=spacy_model,
    )
    print(f"[INFO] Active backend: {backend_name}")

    # ── Run NER ────────────────────────────────────────────────────────
    print("[INFO] Running NER extraction … (this may take a few minutes)")
    results = []
    for i, row in df.iterrows():
        loc, county, score, n_ents = extract_location_ner(
            row.get("title"), row.get("text"), ner
        )
        results.append({
            "ner_location": loc,
            "ner_county":   county,
            "ner_score":    score,
            "ner_n_entities": n_ents,
        })
        if (i + 1) % 50 == 0:
            print(f"  … {i+1}/{len(df)} records processed")

    ner_df = pd.DataFrame(results, index=df.index)
    df = pd.concat([df, ner_df], axis=1)
    df["ner_backend"] = backend_name

    # ── Three-way agreement ───────────────────────────────────────────
    df["agreement3"] = df.apply(
        lambda r: compare3(
            r.get("gaz_location"), r.get("gaz_county"),
            r.get("nlp_location"), r.get("nlp_county"),
            r.get("ner_location"), r.get("ner_county"),
        ),
        axis=1,
    )

    # ── Save outputs ───────────────────────────────────────────────────
    out_cols = [
        "source_file", "date_iso", "year", "title",
        "gaz_location", "gaz_county",
        "nlp_location", "nlp_county",
        "ner_location", "ner_county", "ner_score",
        "agreement3", "ner_backend",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    df[out_cols].to_csv(out / "comparison3.csv", index=False, encoding="utf-8-sig")
    df.to_csv(out / "ner_results.csv", index=False, encoding="utf-8-sig")

    # ── Statistics ─────────────────────────────────────────────────────
    n = len(df)
    ag = df["agreement3"].value_counts()

    gaz_found = df["gaz_location"].notna().sum()
    nlp_found = df["nlp_location"].notna().sum() if df["nlp_location"].notna().any() else 0
    ner_found = df["ner_location"].notna().sum()

    # NER precision proxy: % of NER finds that agree with gazetteer county
    ner_gaz_overlap = df[
        df["ner_county"].notna() & df["gaz_county"].notna()
    ].apply(lambda r: fold(str(r["ner_county"])) == fold(str(r["gaz_county"])), axis=1).sum()
    ner_with_gaz = (df["ner_county"].notna() & df["gaz_county"].notna()).sum()
    ner_precision = ner_gaz_overlap / ner_with_gaz if ner_with_gaz else 0

    # New toponyms: NER found something, gaz did not, county resolved
    ner_new = df[
        df["gaz_location"].isna() &
        df["ner_location"].notna() &
        df["ner_county"].notna()
    ]

    lines = [
        "=" * 65,
        "  THREE-WAY LOCATION EXTRACTION COMPARISON",
        f"  NER backend: {backend_name}",
        "=" * 65,
        f"  Total records                            : {n}",
        "",
        "  COVERAGE",
        f"  Gazetteer                                : {gaz_found:4d}  ({gaz_found/n*100:.1f}%)",
        f"  Rule-based NLP                           : {nlp_found:4d}  ({nlp_found/n*100:.1f}%)",
        f"  NER ({backend_name[:30]:30s}) : {ner_found:4d}  ({ner_found/n*100:.1f}%)",
        "",
        "  THREE-WAY AGREEMENT",
        f"  ALL_AGREE    (all three, same county)    : {ag.get('ALL_AGREE',0):4d}",
        f"  GAZ_NER_AGREE                            : {ag.get('GAZ_NER_AGREE',0):4d}",
        f"  GAZ_NLP_AGREE                            : {ag.get('GAZ_NLP_AGREE',0):4d}",
        f"  NLP_NER_AGREE                            : {ag.get('NLP_NER_AGREE',0):4d}",
        f"  GAZ_ONLY                                 : {ag.get('GAZ_ONLY',0):4d}",
        f"  NER_ONLY                                 : {ag.get('NER_ONLY',0):4d}",
        f"  NLP_ONLY                                 : {ag.get('NLP_ONLY',0):4d}",
        f"  PARTIAL_DISAGREE                         : {ag.get('PARTIAL_DISAGREE',0):4d}",
        f"  ALL_NONE                                 : {ag.get('ALL_NONE',0):4d}",
        "",
        "  NER QUALITY METRICS",
        f"  Precision vs gazetteer (county-level)    : {ner_precision*100:.1f}%",
        f"  New toponyms (NER found, gaz missed,",
        f"    county resolved)                       : {len(ner_new):4d}",
        "",
        "  NEW TOPONYMS FOUND BY NER (not in gazetteer, county resolved)",
    ]
    for _, row in ner_new.iterrows():
        lines.append(
            f"    [{row.get('ner_county','?'):20s}]  "
            f"{row.get('ner_location','?'):30s}  "
            f"score={row.get('ner_score',0):.3f}  "
            f"title={str(row.get('title',''))[:60]}"
        )

    lines += ["", "=" * 65]
    report = "\n".join(lines)
    print(report)
    (out / "comparison3_summary.txt").write_text(report, encoding="utf-8")

    # ── Per-year table ─────────────────────────────────────────────────
    if "year" in df.columns:
        yr = df.dropna(subset=["year"]).copy()
        yr["year"] = yr["year"].astype(int)
        yr_tbl = yr.groupby("year").agg(
            n_records   = ("year", "count"),
            gaz_found   = ("gaz_location", lambda s: s.notna().sum()),
            nlp_found   = ("nlp_location", lambda s: s.notna().sum()),
            ner_found   = ("ner_location", lambda s: s.notna().sum()),
            all_agree   = ("agreement3",   lambda s: (s == "ALL_AGREE").sum()),
            gaz_ner     = ("agreement3",   lambda s: (s == "GAZ_NER_AGREE").sum()),
        ).reset_index()
        yr_tbl["gaz_pct"] = (yr_tbl["gaz_found"] / yr_tbl["n_records"] * 100).round(1)
        yr_tbl["nlp_pct"] = (yr_tbl["nlp_found"] / yr_tbl["n_records"] * 100).round(1)
        yr_tbl["ner_pct"] = (yr_tbl["ner_found"] / yr_tbl["n_records"] * 100).round(1)
        yr_tbl.to_csv(out / "per_year_comparison3.csv", index=False, encoding="utf-8-sig")

    print(f"\n[DONE] Outputs in: {out.resolve()}")


# =====================================================================
# 8.  CLI
# =====================================================================

def main():
    p = argparse.ArgumentParser(
        description="Transformer/spaCy NER location extractor + three-way comparison.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Installation (run once):
  pip install transformers torch       # for transformer backend
  pip install spacy                    # for spaCy backend
  python -m spacy download ro_core_news_lg   # best Romanian model
  python -m spacy download ro_core_news_sm   # smaller alternative

Examples:
  # Auto-select best available backend:
  python extract_location_ner.py --input protests_with_location.csv

  # Force transformer backend:
  python extract_location_ner.py --backend transformer --input ...

  # Force spaCy with a specific model:
  python extract_location_ner.py --backend spacy --spacy_model ro_core_news_sm --input ...

  # Use a different transformer model:
  python extract_location_ner.py \\
      --transformer_model racai/bert-base-romanian-cased \\
      --input protests_with_location.csv
""",
    )
    p.add_argument("--input", required=True,
                   help="Path to protests_with_location.csv")
    p.add_argument("--outdir", default="output_ner_comparison",
                   help="Output directory (default: output_ner_comparison)")
    p.add_argument("--backend", choices=["transformer", "spacy"], default=None,
                   help="Force a specific NER backend (default: auto-select)")
    p.add_argument(
        "--transformer_model",
        default="stefan-it/romanian-bert-ner",
        help="HuggingFace model ID for transformer backend "
             "(must be a token-classification/NER fine-tune, "
             "NOT a base MLM model)",
    )
    p.add_argument("--spacy_model", default=None,
                   help="spaCy model name (default: auto-detect best Romanian model)")
    args = p.parse_args()

    run(
        input_path=args.input,
        outdir=args.outdir,
        backend=args.backend,
        transformer_model=args.transformer_model,
        spacy_model=args.spacy_model,
    )


if __name__ == "__main__":
    main()
