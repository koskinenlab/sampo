#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Preprocess Input Data for SAMPO Pipeline

Maps source CSV columns to required schema (patient_id, date, text),
cleans text by merging overlapping/redundant sequences (overlap method) or
removing similar paragraphs (TF-IDF method), calculates text length, and assigns stratification.

Deduplication must run before stratification so batch-size assignment reflects
the actual text length that will be processed by the pipeline.

Usage:
    python preprocess_input.py --input source.csv --output data/input_records.csv
    python preprocess_input.py --input source.csv --output data/input_records.csv \
        --patient-id-col subject_id --date-col encounter_date --text-col clinical_note
    python preprocess_input.py -i source.csv -o data/finetuning_sample.csv --sample 300 --seed 42

Stratum rules (text length -> batch size, H100 defaults):
    max >10k: 1, very_long 5k-10k: 5, long 2k-5k: 10, medium 900-2k: 30, short 0-899: 40

Author: SAMPO Pipeline
"""

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


# =============================================================================
# DEFAULT COLUMN MAPPING
# Map required output columns to common source column names.
# Override via CLI: --patient-id-col, --date-col, --text-col
# =============================================================================

DEFAULT_COLUMN_MAPPING = {
    "patient_id": "patient_id",  # or: subject_id, id, patient_id
    "date": "date",              # or: encounter_date, record_date, date
    "text": "text",              # or: clinical_note, note, record_text
}


# =============================================================================
# STRATUM RULES: (min_len, max_len) -> (stratum_name, batch_size)
# Ranges are checked in order; first match wins.
# Format: list of (max_len_inclusive, stratum_name, batch_size)
# A range is min_prev to max (exclusive min_prev for first, 0)
# =============================================================================

# Experimental defaults from single H100 GPU
DEFAULT_STRATUM_RULES = [
    # (max_len, stratum_name, batch_size) - ranges: (min_prev, max_len]
    (1000000, "max", 1),       # >10000 chars
    (10000, "very_long", 5),   # 5000-10000
    (4999, "long", 10),        # 2000-4999
    (1999, "medium", 30),      # 900-1999
    (899, "short", 40),        # 0-899
]


# =============================================================================
# TEXT DEDUPLICATION
# Must run before stratification so batch sizes reflect actual processed length
# =============================================================================

def find_best_overlap(segment1: str, segment2: str) -> int:
    """Find longest overlap where suffix of segment1 matches prefix of segment2."""
    max_overlap = min(len(segment1), len(segment2))
    for overlap_length in range(max_overlap, 0, -1):
        if segment1[-overlap_length:] == segment2[:overlap_length]:
            return overlap_length
    return 0


def remove_redundant_sequences(concatenated_text: str, delimiter: str = "||") -> str:
    """
    Merge overlapping/redundant consecutive segments.
    Splits by delimiter, merges segments where suffix of previous matches prefix of current.
    """
    segments = concatenated_text.split(delimiter)
    if not segments:
        return ""
    aligned_segments = [segments[0]]
    for i in range(1, len(segments)):
        previous_segment = aligned_segments[-1]
        current_segment = segments[i]
        overlap_length = find_best_overlap(previous_segment, current_segment)
        if overlap_length > 0:
            merged_segment = previous_segment + current_segment[overlap_length:]
            aligned_segments[-1] = merged_segment
        else:
            aligned_segments.append(current_segment)
    return delimiter.join(aligned_segments)


def _preprocess_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def _split_and_clean_paragraphs(text: str) -> List[str]:
    text = re.sub(r'[\r\n]+', '\n', text)
    raw_paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    raw_paragraphs = [p for p in raw_paragraphs if not re.fullmatch(r'[-#\s]+', p)]
    cleaned_paragraphs = []
    buffer = []
    for p in raw_paragraphs:
        if len(p) < 71:
            buffer.append(p)
        else:
            if buffer:
                cleaned_paragraphs.append('§appended§'.join(buffer))
                buffer = []
            cleaned_paragraphs.append(p)
    if buffer:
        cleaned_paragraphs.append('§appended§'.join(buffer))
    return cleaned_paragraphs


def remove_paragraph_duplicates(text: str, similarity_threshold: float = 0.7) -> str:
    """Remove duplicate/similar paragraphs within text (matches pipeline logic)."""
    paragraphs = _split_and_clean_paragraphs(text)
    preprocessed_paragraphs = [_preprocess_text(p) for p in paragraphs]
    if not preprocessed_paragraphs:
        return ''
    vectorizer = TfidfVectorizer(stop_words=None, ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(preprocessed_paragraphs)
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        return '\n'.join(dict.fromkeys(paragraphs)).replace('§appended§', '\n')
    similarity_matrix = cosine_similarity(tfidf_matrix)
    unique_indices = []
    seen_indices = set()
    for i in range(len(paragraphs)):
        if i in seen_indices:
            continue
        similar_indices = [
            j for j in range(len(paragraphs))
            if i != j and j not in seen_indices and similarity_matrix[i][j] > similarity_threshold
        ]
        all_similar = [i] + similar_indices
        longest_idx = max(all_similar, key=lambda idx: len(paragraphs[idx]))
        unique_indices.append(longest_idx)
        seen_indices.update(all_similar)
    unique_indices.sort()
    unique_paragraphs = [paragraphs[i] for i in unique_indices]
    junique_paragraphs = '\n'.join(unique_paragraphs)
    junique_paragraphs = re.sub(r'\s+', ' ', junique_paragraphs)
    final = re.sub(r"§appended§\s*", "\n", junique_paragraphs)
    return final


def parse_stratum_rules(s: str) -> List[Tuple[int, str, int]]:
    """
    Parse stratum rules from string like "6000:long:10,2000:medium:30,1000:short:60"
    or "2000-6000:10,1000-2000:30,0-1000:60" (max:name:batch format).
    """
    rules = []
    for part in s.split(","):
        part = part.strip()
        if ":" in part:
            tokens = part.split(":")
            if len(tokens) == 3:
                max_len = int(tokens[0])
                name = tokens[1]
                batch = int(tokens[2])
                rules.append((max_len, name, batch))
            elif len(tokens) == 2:
                # Simple: max:batch (stratum auto-named)
                max_len = int(tokens[0])
                batch = int(tokens[1])
                name = f"stratum_{len(rules)}"
                rules.append((max_len, name, batch))
    return rules if rules else None


def map_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """Rename source columns to required names (patient_id, date, text)."""
    out = df.copy()
    for target, source in mapping.items():
        if source not in out.columns:
            raise ValueError(f"Source column '{source}' not found. Available: {list(out.columns)}")
        if source != target:
            out = out.rename(columns={source: target})
    return out


def stratified_sample(
    df: pd.DataFrame, n: int, strata_col: str, seed: int
) -> pd.DataFrame:
    """Sample n rows proportionally from each stratum."""
    total = len(df)
    if n >= total:
        return df
    g = df.groupby(strata_col, group_keys=False)
    stratum_sizes = g.size()
    targets = (n * stratum_sizes / total).round().astype(int)
    diff = n - targets.sum()
    if diff != 0:
        idx = stratum_sizes.index[0] if diff > 0 else stratum_sizes.index[-1]
        targets = targets.copy()
        targets.loc[idx] = targets.loc[idx] + diff
    sampled = []
    for stratum, group in g:
        k = min(int(targets.get(stratum, 0)), len(group))
        if k > 0:
            sampled.append(group.sample(n=k, random_state=seed))
    return pd.concat(sampled, ignore_index=True) if sampled else df.head(0)


def assign_stratum(
    text_lengths: pd.Series,
    rules: List[Tuple[int, str, int]]
) -> Tuple[pd.Series, pd.Series]:
    """
    Assign stratum name and batch_size based on text length.
    Rules are (max_len, stratum_name, batch_size). Ranges: (min_prev, max_len] per rule.
    Sorted by max_desc: e.g. 6000 (2000-6000), 2000 (1000-2000), 1000 (0-1000).
    """
    stratum = pd.Series(index=text_lengths.index, dtype=object)
    batch_size = pd.Series(index=text_lengths.index, dtype="Int64")

    sorted_rules = sorted(rules, key=lambda x: x[0], reverse=True)

    for i, (max_len, name, batch) in enumerate(sorted_rules):
        min_prev = sorted_rules[i + 1][0] + 1 if i + 1 < len(sorted_rules) else 0
        mask = (text_lengths >= min_prev) & (text_lengths <= max_len)
        stratum.loc[mask] = name
        batch_size.loc[mask] = batch

    return stratum, batch_size


def preprocess(
    input_path: str,
    output_path: str,
    column_mapping: Dict[str, str],
    stratum_rules: List[Tuple[int, str, int]],
    keep_extra_columns: bool = True,
    similarity_threshold: float = 0.7,
    dedup_method: str = "overlap",
    delimiter: str = "||",
    sample_size: Optional[int] = None,
    seed: int = 42,
    stratified_sample_flag: bool = False,
) -> pd.DataFrame:
    """
    Load, map, deduplicate text, and preprocess input CSV.

    Deduplication runs before stratification so batch-size assignment reflects
    the actual text length that will be processed by the pipeline.

    Returns:
        Processed DataFrame (also saved to output_path).
    """
    print(f"Loading: {input_path}")
    df = pd.read_csv(input_path, dtype=str)

    print("Mapping input columns to required schema")
    df = map_columns(df, column_mapping)

    required = ["patient_id", "date", "text"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing after mapping")

    if df.empty or df["text"].fillna("").str.strip().eq("").any():
        raise ValueError("Every record must contain nonempty text")

    # Diagnose segment delimiters in data (helps debug CSV vs RDS differences)
    txt = df["text"]
    n_newline = txt.str.contains("\n", regex=False).sum()
    n_crlf = txt.str.contains("\r\n", regex=False).sum()
    n_pipe_space = txt.str.contains(" | | ", regex=False).sum()
    n_pipe = txt.str.contains("||", regex=False).sum()
    n_escaped_newline = txt.str.contains("\\n", regex=False).sum()  # literal backslash-n
    print(f"  Delimiter check: newline {n_newline}, CRLF {n_crlf}, '||' {n_pipe}, ' | | ' {n_pipe_space}, literal \\n {n_escaped_newline}")

    # Deduplicate (before stratification - must match pipeline logic)
    if dedup_method == "overlap":
        print(f"Removing redundant sequences (delimiter={repr(delimiter)})...")
        len_before = df["text"].str.len()
        rows_with_segments = df["text"].str.contains(delimiter, regex=False).sum()
        print(f"  Rows containing delimiter: {rows_with_segments} / {len(df)}")
        df["text"] = df["text"].apply(
            lambda x: remove_redundant_sequences(str(x), delimiter)
        )
        len_after = df["text"].str.len()
        shortened = (len_before > len_after).sum()
        total_reduction = (len_before - len_after).sum()
        print(f"  Rows shortened by dedup: {shortened} / {len(df)}, total chars removed: {total_reduction}")
    else:
        print(f"Deduplicating paragraphs (similarity_threshold={similarity_threshold})...")
        df["text"] = df["text"].apply(
            lambda x: remove_paragraph_duplicates(str(x), similarity_threshold)
        )

    # Calculate text length on deduplicated text
    df["text_length"] = df["text"].apply(len)
    print(f"Text length range: {df['text_length'].min()} - {df['text_length'].max()}")

    # Assign stratum and batch_size
    df["text_length_stratum"], df["batch_size"] = assign_stratum(
        df["text_length"], stratum_rules
    )
    if df["text_length"].eq(0).any() or df["text_length_stratum"].isna().any():
        raise ValueError("Empty preprocessed text or missing stratum; check input and rules")

    # Summary by stratum
    print("\nStratum distribution:")
    summary = df.groupby("text_length_stratum").agg(
        count=("text_length", "count"),
        min_len=("text_length", "min"),
        max_len=("text_length", "max"),
        batch_size=("batch_size", "first")
    )
    print(summary.to_string())

    # Optional sampling for fine-tuning subset
    if sample_size is not None and sample_size > 0:
        n_total = len(df)
        n_take = min(sample_size, n_total)
        if stratified_sample_flag and "text_length_stratum" in df.columns:
            df = stratified_sample(df, n_take, "text_length_stratum", seed)
            print(f"\nStratified sampling: {n_take} of {n_total} records (seed={seed})")
        else:
            df = df.sample(n=n_take, random_state=seed)
            print(f"\nRandom sampling: {n_take} of {n_total} records (seed={seed})")

    # Optionally drop extra columns (keep only required + derived)
    if not keep_extra_columns:
        df = df[["patient_id", "date", "text", "text_length", "text_length_stratum", "batch_size"]]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8", errors="replace")
    print(f"\nSaved: {output_path} ({len(df)} rows)")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess input CSV for SAMPO pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default mapping (columns already named patient_id, date, text)
  python preprocess_input.py -i source.csv -o data/input_records.csv

  # Custom column mapping
  python preprocess_input.py -i source.csv -o data/input_records.csv \\
      --patient-id-col subject_id --date-col encounter_date --text-col clinical_note

  # Custom stratum rules: 5000-10000:5, 900-5000:20, 0-899:40
  python preprocess_input.py -i source.csv -o data/input_records.csv \\
      --stratum-rules "10000:long:5,5000:medium:20,899:short:40"

  # Create 300-record sample for initial fine-tuning
  python preprocess_input.py -i source.csv -o data/finetuning_sample.csv --sample 300 --seed 42
        """
    )
    parser.add_argument("--input", "-i", required=True, help="Input CSV path")
    parser.add_argument("--output", "-o", required=True, help="Output CSV path")
    parser.add_argument(
        "--patient-id-col",
        default=None,
        help="Source column for patient_id (default: patient_id)"
    )
    parser.add_argument(
        "--date-col",
        default=None,
        help="Source column for date (default: date)"
    )
    parser.add_argument(
        "--text-col",
        default=None,
        help="Source column for text (default: text)"
    )
    parser.add_argument(
        "--stratum-rules",
        default=None,
        help='Stratum rules: "max1:name1:batch1,max2:name2:batch2" (e.g. 6000:long:10,2000:medium:30,899:short:40)'
    )
    parser.add_argument(
        "--drop-extra-columns",
        action="store_true",
        help="Keep only patient_id, date, text, text_length, stratum, batch_size"
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.7,
        help="Similarity threshold for TF-IDF deduplication (default: 0.7)"
    )
    parser.add_argument(
        "--dedup-method",
        choices=["overlap", "tfidf"],
        default="overlap",
        help="Deduplication method: overlap (merge redundant sequences) or tfidf (similarity-based)"
    )
    parser.add_argument(
        "--segment-delimiter",
        default="||",
        help='Delimiter for overlap-based dedup (default: "||"). Use " | | " for space-pipe variant, "newline" for \\n.'
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Sample up to N records for fine-tuning subset (e.g. 100-500). If dataset has fewer rows, output all."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling reproducibility (default: 42). Used only when --sample is set."
    )
    parser.add_argument(
        "--stratified-sample",
        action="store_true",
        help="Sample proportionally from each text_length_stratum (use with --sample)"
    )

    args = parser.parse_args()

    # Resolve delimiter aliases
    delimiter = args.segment_delimiter
    if delimiter.lower() == "newline":
        delimiter = "\n"
    elif delimiter.lower() == "escaped_newline":
        delimiter = "\\n"  # literal backslash + n (common when CSV exports escape newlines)
    elif delimiter == "\\n":
        delimiter = "\n"
    elif delimiter.lower() == "space_pipe":
        delimiter = " | | "  # space-pipe-space-pipe-space

    mapping = {
        "patient_id": args.patient_id_col or DEFAULT_COLUMN_MAPPING["patient_id"],
        "date": args.date_col or DEFAULT_COLUMN_MAPPING["date"],
        "text": args.text_col or DEFAULT_COLUMN_MAPPING["text"],
    }

    if args.stratum_rules:
        stratum_rules = parse_stratum_rules(args.stratum_rules)
        if not stratum_rules:
            print("ERROR: Could not parse stratum rules")
            sys.exit(1)
    else:
        stratum_rules = DEFAULT_STRATUM_RULES

    preprocess(
        args.input,
        args.output,
        mapping,
        stratum_rules,
        keep_extra_columns=not args.drop_extra_columns,
        similarity_threshold=args.similarity_threshold,
        dedup_method=args.dedup_method,
        delimiter=delimiter,
        sample_size=args.sample,
        seed=args.seed,
        stratified_sample_flag=args.stratified_sample,
    )


if __name__ == "__main__":
    main()
