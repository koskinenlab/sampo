#!/usr/bin/env python
"""Recover explicitly failed extractions without replacing successful results.

Temporary clinical files stay beside the destination in a private temporary
folder. Historical CSVs require an explicit --legacy-null-as-failure assumption.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import ENTITY_DEFINITIONS, TEMPERATURE_START, TEMPERATURE_END, RETRY_TEMPERATURE_ESCALATION


def entity_prefix(entity):
    for old, new in [(" ", "_"), ("(", ""), (")", ""), (",", ""), (".", ""), ("-", "_")]:
        entity = entity.replace(old, new)
    return entity


def failure_mask(df, prefix, legacy_null_as_failure=False):
    status = f"{prefix}_status"
    if status in df:
        if not df[status].isin(["success", "not_documented", "failed"]).all():
            raise ValueError(f"Unknown or missing status in {status}")
        return df[status].eq("failed")
    if not legacy_null_as_failure:
        raise ValueError("CSV lacks statuses; use --legacy-null-as-failure only after reviewing clinical nulls")
    return df[f"{prefix}_value"].isna()


def merge_recovery(original, recovered, prefix, failed_mask):
    """Match unique row IDs, not potentially ambiguous patient/date/text tuples."""
    if "_sampo_row_id" not in recovered or recovered['_sampo_row_id'].duplicated().any():
        raise ValueError("Recovery output requires unique row IDs")
    expected = set(original.index[failed_mask])
    if set(recovered['_sampo_row_id']) != expected:
        raise ValueError("Recovery output does not match selected input rows")
    status = f"{prefix}_status"
    if status not in recovered or not recovered[status].isin(['success', 'not_documented', 'failed']).all():
        raise ValueError("Recovery output has invalid statuses")
    value = f"{prefix}_value"
    if value not in recovered or not recovered[status].eq("success").equals(recovered[value].notna()):
        raise ValueError("Recovered values and statuses disagree")
    if recovered[status].eq("not_documented").any() and not ENTITY_DEFINITIONS.get(prefix, {}).get("allow_null"):
        raise ValueError("Unexpected null for required entity")
    for column in ("requested_temperature", "retry_temperature_policy"):
        if column in original and (column not in recovered or not recovered[column].eq(original[column].iat[0]).all()):
            raise ValueError("Recovery settings differ from the source run")
    result = original.copy()
    for _, row in recovered.iterrows():
        if row[status] == 'failed':
            continue
        idx = row['_sampo_row_id']
        for suffix in ('value', 'summary', 'status', 'label', 'severity', 'severity_label'):
            col = f'{prefix}_{suffix}'
            if col in recovered:
                if col not in result:
                    result[col] = pd.NA
                result.at[idx, col] = row[col]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', '-i', required=True)
    parser.add_argument('--output', '-o')
    parser.add_argument('--entity', '-e', choices=list(ENTITY_DEFINITIONS))
    parser.add_argument('--model-path', type=Path, help='Local model directory used for the original run')
    parser.add_argument('--legacy-null-as-failure', action='store_true')
    args = parser.parse_args()
    source = Path(args.input).resolve()
    destination = Path(args.output).resolve() if args.output else source.with_name(source.stem + '_rerun.csv')
    if destination == source or destination.exists():
        parser.error('Choose a new output file; existing results are never overwritten')
    df = pd.read_csv(source, dtype={"patient_id": str})
    if '_sampo_row_id' in df:
        parser.error('Reserved _sampo_row_id column already exists')
    entities = [args.entity] if args.entity else [e for e in ENTITY_DEFINITIONS if f'{entity_prefix(e)}_value' in df]
    if not entities:
        parser.error('No configured entities found in input')
    temperature = TEMPERATURE_START
    if 'requested_temperature' in df:
        temperatures = pd.to_numeric(df['requested_temperature'], errors='coerce')
        if temperatures.empty or temperatures.isna().any() or temperatures.nunique() != 1:
            parser.error('Recovery requires one known source temperature')
        temperature = temperatures.iat[0]
    elif TEMPERATURE_START != TEMPERATURE_END:
        parser.error('Historical recovery requires one configured temperature')
    policy = 'escalate' if RETRY_TEMPERATURE_ESCALATION else 'fixed'
    if 'retry_temperature_policy' in df and not df['retry_temperature_policy'].eq(policy).all():
        parser.error('Configured retry policy differs from source results')
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Destination must be an approved, access-controlled location. TemporaryDirectory
    # provides restrictive permissions on supported platforms and cleanup on error.
    with tempfile.TemporaryDirectory(prefix='.sampo-recovery-', dir=destination.parent) as temp:
        workspace = Path(temp)
        for entity in entities:
            prefix = entity_prefix(entity)
            mask = failure_mask(df, prefix, args.legacy_null_as_failure)
            if not mask.any():
                continue
            subset = df.loc[mask].copy()
            subset['_sampo_row_id'] = subset.index
            input_path = workspace / 'input.csv'
            output_path = workspace / f'{prefix}.csv'
            subset.to_csv(input_path, index=False)
            subprocess.run([
                sys.executable, str(PROJECT_ROOT / 'gpt_oss_pipeline.py'),
                '--input', str(input_path), '--output-dir', str(workspace),
                '--output-name', output_path.name, '--entities', entity,
                '--temperature', str(temperature),
                *(['--model-path', str(args.model_path.resolve())] if args.model_path else []),
            ], cwd=PROJECT_ROOT, check=True)
            df = merge_recovery(df, pd.read_csv(output_path), prefix, mask)
        df.to_csv(destination, index=False, encoding='utf-8', mode='x')
    print('Recovery complete; input preserved and temporary files removed.')


if __name__ == '__main__':
    main()
