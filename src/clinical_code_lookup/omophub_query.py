# pip install omophub pandas openpyxl

import json
import datetime
import pandas as pd
from omophub import OMOPHub

# ─────────────────────────────────────────────
# Configuration — loaded from NICE_config.json
# ─────────────────────────────────────────────
# All runtime settings live in NICE_config.json (same directory as this script).
# Do not hardcode values here — edit the config file instead.

import os

_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "config", "NICE_config.json")

with open(_CONFIG_PATH, encoding="utf-8") as _f:
    _CONFIG = json.load(_f)

# ── OMOPHub settings ──────────────────────────────────────────────────────────
API_KEY             = _CONFIG["omophub"]["api_key"]
TARGET_VOCABULARIES = _CONFIG["omophub"]["vocabularies"]
SEARCH_TERM         = _CONFIG["omophub"]["search_term"]
PAGE_SIZE           = _CONFIG["omophub"]["page_size"]
DOMAIN_ID           = _CONFIG["omophub"]["domain_id"]

# ── UMLS enrichment settings ──────────────────────────────────────────────────
# Control enrichment from NICE_config.json:
#   "UMLS_expand": "yes"  → run umls_enrichment.py after the OMOPHub query
#   "UMLS_expand": "no"   → skip enrichment, return OMOPHub results only
RUN_UMLS_ENRICHMENT = _CONFIG["umls"]["UMLS_expand"].strip().lower() == "yes"
UMLS_API_KEY        = _CONFIG["umls"]["api_key"]

# ─────────────────────────────────────────────
# Helper: run one search per vocabulary
# ─────────────────────────────────────────────

def query_vocabulary(client: OMOPHub, search_term: str, vocab_id: str,
                     page_size: int = 20, domain_id: str | None = None) -> list[dict]:
    """
    Query a single vocabulary and return a flat list of result dicts,
    each annotated with query metadata for later indexing.
    """
    kwargs = dict(
        vocabulary_ids=[vocab_id],
        page_size=page_size,
    )
    if domain_id:
        kwargs["domain_ids"] = [domain_id]

    try:
        response = client.search.basic(search_term, **kwargs)
        # OMOPHub returns a list directly or an object with a .data attribute
        raw = response if isinstance(response, list) else response.get("data", response)
    except Exception as exc:
        print(f"  [WARN] Query failed for {vocab_id}: {exc}")
        return []

    # annotate every row with query metadata so the DataFrame is self-describing
    query_ts = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    annotated = []
    for record in raw:
        row = dict(record)  # dupe to avoid mutating orig
        row["_query_term"]       = search_term
        row["_query_vocabulary"] = vocab_id
        row["_vocabulary_label"] = TARGET_VOCABULARIES.get(vocab_id, vocab_id)
        row["_query_domain"]     = domain_id or "all"
        row["_queried_at_utc"]   = query_ts
        row["_source_workflow"]  = "Primary (OMOPHub)"
        annotated.append(row)

    return annotated


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    client = OMOPHub(api_key=API_KEY)

    all_results: list[dict] = []

    print(f"\nQuerying OMOPHub for: '{SEARCH_TERM}'")
    print(f"Vocabularies: {', '.join(TARGET_VOCABULARIES.keys())}\n")

    for vocab_id, vocab_label in TARGET_VOCABULARIES.items():
        print(f"  → {vocab_label} ({vocab_id}) …", end=" ", flush=True)
        rows = query_vocabulary(client, SEARCH_TERM, vocab_id,
                                page_size=PAGE_SIZE, domain_id=DOMAIN_ID)
        all_results.extend(rows)
        print(f"{len(rows)} result(s)")

    if not all_results:
        print("\nNo results returned. Check search term and API key.")
        return

    # ─── Build DataFrame ───────────────────────────────────────────────────
    df = pd.DataFrame(all_results)

    # re-order columns: metadata first, then clinical fields
    meta_cols = [c for c in df.columns if c.startswith("_")]
    clinical_cols = [c for c in df.columns if not c.startswith("_")]

    # drop the raw search_terms tsquery string — it's noisy and not useful
    # for presentation. Sally can re-add it by removing this line.
    clinical_cols = [c for c in clinical_cols if c != "search_terms"]

    df = df[meta_cols + clinical_cols]

    # normalise standard_concept: "S" → "Standard", None → "Non-standard"
    if "standard_concept" in df.columns:
        df["standard_concept"] = df["standard_concept"].map(
            {"S": "Standard", "C": "Classification"}
        ).fillna("Non-standard")

    # parse date columns to proper datetime
    for date_col in ("valid_start_date", "valid_end_date"):
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True)

    # ─── Console preview ───────────────────────────────────────────────────
    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.max_rows", None)

    print(f"\n{'='*70}")
    print(f"  Results summary — {len(df)} total concepts")
    print(f"{'='*70}")
    print(df.groupby("_query_vocabulary")[["concept_id"]].count()
            .rename(columns={"concept_id": "count"})
            .to_string())

    print(f"\n{'─'*70}")
    print("  Full results (key columns)\n")

    display_cols = [
        "_source_workflow", "_query_vocabulary", "concept_id", "concept_code",
        "concept_name", "domain_id", "concept_class_id", "standard_concept",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    print(df[display_cols].to_string(index=False))

    # ─── Slice helpers ─────────────────────────────────────────────────────

    snomed_df   = df[df["_query_vocabulary"] == "SNOMED"]
    icd10_df    = df[df["_query_vocabulary"] == "ICD10"]
    standard_df = df[df["standard_concept"] == "Standard"]

    print(f"\n{'─'*70}")
    print("  Slice sizes:")
    print(f"    SNOMED only          : {len(snomed_df)}")
    print(f"    ICD-10 only          : {len(icd10_df)}")
    print(f"    Standard concepts    : {len(standard_df)}")

    # ─── Save outputs ──────────────────────────────────────────────────────
    timestamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base_name = f"omophub_{SEARCH_TERM.replace(' ', '_')}_{timestamp}"
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "omophub")
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    csv_path  = os.path.join(base_dir, f"{base_name}.csv")
    json_path = os.path.join(base_dir, f"{base_name}.json")

    # CSV — all rows, all columns
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n  CSV  saved → {csv_path}")

    # json out
    df_json = df.copy()
    for col in df_json.select_dtypes(include=["datetimetz"]).columns:
        df_json[col] = df_json[col].astype(str)

    records = df_json.to_dict(orient="records")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "query_metadata": {
                    "search_term":   SEARCH_TERM,
                    "vocabularies":  list(TARGET_VOCABULARIES.keys()),
                    "page_size":     PAGE_SIZE,
                    "domain_filter": DOMAIN_ID or "all",
                    "total_results": len(df),
                    "exported_at":   datetime.datetime.utcnow().isoformat() + "Z",
                },
                "results": records,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"  JSON saved → {json_path}")

    print(f"\nDone. {len(df)} concepts across "
          f"{df['_query_vocabulary'].nunique()} vocabularies.\n")

    # ─── UMLS enrichment ────────────────────────────────────────
    # runs when RUN_UMLS_ENRICHMENT = True
    # produces separate suggestions df and saves _suggestions.csv/.json
    suggestions_df = None

    if RUN_UMLS_ENRICHMENT:
        if UMLS_API_KEY == "YOUR_UMLS_API_KEY_HERE":
            print("[WARN] RUN_UMLS_ENRICHMENT is True but UMLS_API_KEY has not "
                  "been set. Skipping enrichment.")
        else:
            try:
                from clinical_code_lookup.umls_enrichment import enrich_and_save
                suggestions_df = enrich_and_save(
                    omophub_df    = df,
                    umls_api_key  = UMLS_API_KEY,
                    base_filename = base_name,
                )
            except ImportError:
                print("[WARN] umls_enrichment.py not found in the current directory. "
                      "Skipping enrichment.")

    # Return the full DataFrame, named slices, and suggestions for interactive use
    return {
        "all":         df,
        "snomed":      snomed_df,
        "icd10":       icd10_df,
        "standard":    standard_df,
        "suggestions": suggestions_df,
    }


if __name__ == "__main__":
    results = main()
