# umls_enrichment.py
#
# UMLS enrichment layer for omophub_query.py
#
# After OMOPHub returns clinical codes, this module:
#   1. Normalises each concept name against the UMLS Metathesaurus
#      to find the canonical preferred term and its CUI
#   2. Fetches UMLS relations for that CUI, collecting:
#        - RN  (narrower)    → more specific child concepts
#        - SIB (sibling)     → related concepts at the same level
#        - SY  (synonyms)    → via shared-CUI atoms (lexical variants)
#   3. Returns a 'to-consider' suggestions list alongside each concept,
#      stored in a separate DataFrame that links back to the OMOPHub results
#
# Usage (standalone or imported by omophub_query.py):
#   from umls_enrichment import UMLSEnricher
#   enricher = UMLSEnricher(api_key="YOUR_UMLS_API_KEY")
#   suggestions_df = enricher.enrich(omophub_df)

import os
import time
import datetime
import requests
import pandas as pd
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

UMLS_BASE      = "https://uts-ws.nlm.nih.gov/rest"
UMLS_SEARCH    = f"{UMLS_BASE}/search/current"
UMLS_CONTENT   = f"{UMLS_BASE}/content/current"

# Relation labels we want to surface as 'to-consider' codes
# RN  = narrower (more specific)
# SIB = sibling  (related / same level)
# Synonyms are fetched separately via atoms (same CUI, different strings)
TARGET_RELATIONS = {"RN", "SIB"}

# How many suggestions to cap per relation type, to keep output manageable
MAX_PER_RELATION = 10
MAX_SYNONYMS     = 10

# Polite rate-limit: UMLS allows ~20 req/s; 0.05 s gap keeps us well clear
REQUEST_GAP_SECS = 0.05


# ─────────────────────────────────────────────────────────────────────────────
# UMLSEnricher class
# ─────────────────────────────────────────────────────────────────────────────

class UMLSEnricher:
    """
    Enriches an OMOPHub results DataFrame with UMLS-derived 'to-consider'
    concept suggestions (narrower terms, siblings, and synonyms).
    """

    def __init__(self, api_key: str, verbose: bool = True):
        self.api_key = api_key
        self.verbose = verbose
        self._cui_cache:  dict[str, dict] = {}   # concept_name → CUI result
        self._rel_cache:  dict[str, list] = {}   # CUI → relations list
        self._atom_cache: dict[str, list] = {}   # CUI → atoms list

    # ─── Public method ───────────────────────────────────────────────────────

    def enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main entry point.

        Parameters
        ----------
        df : pd.DataFrame
            The full OMOPHub results DataFrame from omophub_query.py

        Returns
        -------
        pd.DataFrame
            A 'suggestions' DataFrame where each row is one 'to-consider'
            concept linked back to the originating OMOPHub concept_id.
            This can be merged with `df` on concept_id for a joined view.
        """
        suggestion_rows = []

        total = len(df)
        for idx, row in df.iterrows():
            concept_id   = row.get("concept_id")
            concept_name = row.get("concept_name", "")
            vocab        = row.get("_query_vocabulary", "")

            if self.verbose:
                print(f"  [{idx+1}/{total}] Enriching: {concept_name[:60]} "
                      f"({vocab}) …")

            # Step 1: normalise concept_name → CUI
            cui, preferred_term = self._normalise(concept_name)
            if not cui:
                if self.verbose:
                    print(f"    → No UMLS CUI found, skipping.")
                continue

            if self.verbose:
                print(f"    → CUI: {cui}  |  Preferred term: {preferred_term}")

            # Step 2: fetch synonyms (atoms sharing the same CUI)
            synonyms = self._get_synonyms(cui)

            # Step 3: fetch narrower (RN) and sibling (SIB) relations
            relations = self._get_relations(cui)

            # Step 4: build suggestion rows
            queried_at = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"

            for syn in synonyms[:MAX_SYNONYMS]:
                suggestion_rows.append({
                    "source_concept_id":    concept_id,
                    "source_concept_name":  concept_name,
                    "source_vocabulary":    vocab,
                    "umls_cui":             cui,
                    "umls_preferred_term":  preferred_term,
                    "suggestion_type":      "synonym",
                    "suggestion_label":     "Synonym / lexical variant",
                    "suggested_name":       syn["name"],
                    "suggested_cui":        cui,           # same CUI — different string
                    "suggested_source":     syn.get("rootSource", ""),
                    "relation_label":       "SY",
                    "_source_workflow":     "UMLS Expansion",
                    "_enriched_at_utc":     queried_at,
                })

            for rel in relations[:MAX_PER_RELATION * len(TARGET_RELATIONS)]:
                rel_label = rel.get("relationLabel", "")
                if rel_label not in TARGET_RELATIONS:
                    continue

                suggestion_type  = _rel_label_to_type(rel_label)
                suggestion_label = _rel_label_to_human(rel_label)

                suggestion_rows.append({
                    "source_concept_id":    concept_id,
                    "source_concept_name":  concept_name,
                    "source_vocabulary":    vocab,
                    "umls_cui":             cui,
                    "umls_preferred_term":  preferred_term,
                    "suggestion_type":      suggestion_type,
                    "suggestion_label":     suggestion_label,
                    "suggested_name":       rel.get("relatedIdName", ""),
                    "suggested_cui":        _extract_cui(rel.get("relatedId", "")),
                    "suggested_source":     rel.get("rootSource", ""),
                    "relation_label":       rel_label,
                    "_source_workflow":     "UMLS Expansion",
                    "_enriched_at_utc":     queried_at,
                })

        suggestions_df = pd.DataFrame(suggestion_rows)

        if suggestions_df.empty:
            print("\n  [INFO] No UMLS suggestions were returned for this result set.")
            return suggestions_df

        # Deduplicate: same source concept + same suggestion name
        suggestions_df.drop_duplicates(
            subset=["source_concept_id", "suggested_name", "relation_label"],
            inplace=True,
        )

        if self.verbose:
            print(f"\n  Enrichment complete: "
                  f"{len(suggestions_df)} total suggestions for "
                  f"{suggestions_df['source_concept_id'].nunique()} concepts.")

        return suggestions_df

    # ─── UMLS helpers ────────────────────────────────────────────────────────

    def _get(self, url: str, params: dict) -> Optional[dict]:
        """
        Shared GET with API key injection, error handling, and rate limiting.
        """
        params["apiKey"] = self.api_key
        try:
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            time.sleep(REQUEST_GAP_SECS)
            return resp.json()
        except requests.HTTPError as e:
            if resp.status_code == 404:
                return None   # no result — not an error worth logging
            print(f"    [WARN] HTTP {resp.status_code} for {url}: {e}")
            return None
        except Exception as e:
            print(f"    [WARN] Request failed for {url}: {e}")
            return None

    def _normalise(self, concept_name: str) -> tuple[str, str]:
        """
        Search UMLS for a concept name using normalizedString search type.
        Returns (CUI, preferred_term) for the top hit, or ("", "") if none.

        normalizedString removes plural forms, case differences, and minor
        lexical variations — making it the right mode for medical term
        normalisation.
        """
        if concept_name in self._cui_cache:
            cached = self._cui_cache[concept_name]
            return cached["cui"], cached["preferred_term"]

        data = self._get(UMLS_SEARCH, {
            "string":     concept_name,
            "searchType": "normalizedString",
            "pageSize":   1,
        })

        if not data:
            return "", ""

        results = data.get("result", {}).get("results", [])
        if not results or results[0].get("ui") == "NONE":
            # Fall back to words search if normalised returns nothing
            data = self._get(UMLS_SEARCH, {
                "string":     concept_name,
                "searchType": "words",
                "pageSize":   1,
            })
            results = (data or {}).get("result", {}).get("results", [])

        if not results or results[0].get("ui") == "NONE":
            self._cui_cache[concept_name] = {"cui": "", "preferred_term": ""}
            return "", ""

        top = results[0]
        cui  = top.get("ui", "")
        name = top.get("name", "")
        self._cui_cache[concept_name] = {"cui": cui, "preferred_term": name}
        return cui, name

    def _get_synonyms(self, cui: str) -> list[dict]:
        """
        Fetch atoms for a CUI. Atoms that share the same CUI but have
        different string names are lexical variants / synonyms.
        Returns a list of dicts with 'name' and 'rootSource'.
        """
        if cui in self._atom_cache:
            return self._atom_cache[cui]

        data = self._get(f"{UMLS_CONTENT}/CUI/{cui}/atoms", {
            "pageSize": 50,
            "language": "ENG",
        })

        if not data:
            self._atom_cache[cui] = []
            return []

        atoms = data.get("result", [])
        seen  = set()
        syns  = []
        for atom in atoms:
            name = atom.get("name", "").strip()
            if name and name not in seen:
                seen.add(name)
                syns.append({
                    "name":       name,
                    "rootSource": atom.get("rootSource", ""),
                })

        self._atom_cache[cui] = syns
        return syns

    def _get_relations(self, cui: str) -> list[dict]:
        """
        Fetch all relations for a CUI. We filter to TARGET_RELATIONS
        (RN, SIB) in the calling code; here we return all non-suppressible,
        non-obsolete ones.
        """
        if cui in self._rel_cache:
            return self._rel_cache[cui]

        data = self._get(f"{UMLS_CONTENT}/CUI/{cui}/relations", {
            "pageSize": 200,
        })

        if not data:
            self._rel_cache[cui] = []
            return []

        relations = [
            r for r in data.get("result", [])
            if not r.get("suppressible") and not r.get("obsolete")
        ]

        self._rel_cache[cui] = relations
        return relations


# ─────────────────────────────────────────────────────────────────────────────
# Label helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rel_label_to_type(label: str) -> str:
    return {
        "RN":  "narrower",
        "SIB": "sibling",
        "SY":  "synonym",
    }.get(label, label.lower())


def _rel_label_to_human(label: str) -> str:
    return {
        "RN":  "Narrower term (child)",
        "SIB": "Related concept (sibling)",
        "SY":  "Synonym / lexical variant",
    }.get(label, label)


def _extract_cui(uri: str) -> str:
    """
    Pull the CUI from a UMLS URI like
    https://uts-ws.nlm.nih.gov/rest/content/2022AA/CUI/C0011849
    """
    if not uri:
        return ""
    parts = uri.rstrip("/").split("/")
    # CUI always starts with 'C' followed by digits
    for part in reversed(parts):
        if part.startswith("C") and part[1:].isdigit():
            return part
    return parts[-1] if parts else ""


# ─────────────────────────────────────────────────────────────────────────────
# Integration: drop-in addition to omophub_query.py
# ─────────────────────────────────────────────────────────────────────────────

def enrich_and_save(omophub_df: pd.DataFrame,
                    umls_api_key: str,
                    base_filename: str) -> pd.DataFrame:
    """
    Convenience wrapper: enrich an OMOPHub DataFrame and save outputs.

    Parameters
    ----------
    omophub_df    : the DataFrame returned by omophub_query.main()["all"]
    umls_api_key  : UMLS UTS API key (from UTS 'My Profile')
    base_filename : base name used for OMOPHub CSV/JSON (without extension)
                    e.g. "omophub_diabetes_20250318_120000"
                    Suggestions will be saved as base_filename + "_suggestions.*"

    Returns
    -------
    pd.DataFrame of suggestions
    """
    print(f"\n{'='*70}")
    print(f"  UMLS enrichment — {len(omophub_df)} concepts to process")
    print(f"{'='*70}\n")

    enricher     = UMLSEnricher(api_key=umls_api_key)
    suggestions  = enricher.enrich(omophub_df)

    if suggestions.empty:
        return suggestions

    # ── Print summary ───────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  To-consider suggestions by type:\n")
    summary = (
        suggestions
        .groupby(["source_vocabulary", "suggestion_type"])["suggested_name"]
        .count()
        .rename("count")
        .reset_index()
    )
    print(summary.to_string(index=False))

    # ── Preview top suggestions ─────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  Sample suggestions (first 20 rows)\n")
    preview_cols = [
        "source_concept_id", "source_vocabulary", "_source_workflow",
        "suggestion_type", "suggested_name", "suggested_source",
    ]
    preview_cols = [c for c in preview_cols if c in suggestions.columns]
    print(suggestions[preview_cols].head(20).to_string(index=False))

    # ── Save ────────────────────────────────────────────────────────────────
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "omophub")
    os.makedirs(out_dir, exist_ok=True)
    csv_path  = os.path.join(out_dir, f"{base_filename}_suggestions.csv")
    json_path = os.path.join(out_dir, f"{base_filename}_suggestions.json")


    suggestions.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n  CSV  saved → {csv_path}")

    import json
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "enrichment_metadata": {
                    "source_concepts":  len(omophub_df),
                    "total_suggestions": len(suggestions),
                    "suggestion_types":  ["synonym", "narrower", "sibling"],
                    "enriched_at":       datetime.datetime.utcnow().isoformat() + "Z",
                },
                "suggestions": suggestions.to_dict(orient="records"),
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"  JSON saved → {json_path}")

    return suggestions


# ─────────────────────────────────────────────────────────────────────────────
# Example: how to call this from omophub_query.py
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLE_USAGE = """
# ── In omophub_query.py, add at the bottom of main() ──────────────────────

from umls_enrichment import enrich_and_save

UMLS_API_KEY = "YOUR_UMLS_UTS_API_KEY"   # from UTS 'My Profile'

suggestions_df = enrich_and_save(
    omophub_df    = results["all"],      # full OMOPHub DataFrame
    umls_api_key  = UMLS_API_KEY,
    base_filename = base_name,           # reuse the same timestamp base name
)

# Named slices available immediately:
narrower_df  = suggestions_df[suggestions_df["suggestion_type"] == "narrower"]
siblings_df  = suggestions_df[suggestions_df["suggestion_type"] == "sibling"]
synonyms_df  = suggestions_df[suggestions_df["suggestion_type"] == "synonym"]

# Joined view: OMOPHub result + its suggestions side by side
joined_df = results["all"].merge(
    suggestions_df,
    left_on  = "concept_id",
    right_on = "source_concept_id",
    how      = "left",
)
"""

if __name__ == "__main__":
    print("umls_enrichment.py — import this module from omophub_query.py.")
    print("\nExample usage:")
    print(EXAMPLE_USAGE)
