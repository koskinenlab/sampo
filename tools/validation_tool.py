#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Clinical Validation Tool (SAMPO)

Supports validation for:
- Binary (0/1) classifications
- Numeric values (e.g., Apgar scores)
- Categorical classifications (e.g., stroke types)
- Binary with severity (0/1 + mild/severe when present, e.g. menopause symptoms)

Usage (run from project root):
    python tools/validation_tool.py annotate --input results.csv --output annotated.csv
    python tools/validation_tool.py metrics --input annotated.csv
    # For binary_with_severity entities (e.g. menopause_symptom): annotate 0/1, then severity if present
"""

import os
import sys
import argparse
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
)

# Import entity definitions
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from config import ENTITIES, ENTITY_DEFINITIONS
except ImportError:
    ENTITIES = []
    ENTITY_DEFINITIONS = {}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_entity_columns(df: pd.DataFrame) -> Dict[str, dict]:
    """
    Detect entities and their types from DataFrame columns.
    
    Returns:
        Dict mapping entity name to {'type': ..., 'value_col': ..., 'gt_col': ...}
    """
    entities = {}
    
    for col in df.columns:
        if col.endswith('_value'):
            entity_name = col.replace('_value', '')
            
            # Try to determine type from config or data
            if entity_name in ENTITY_DEFINITIONS:
                entity_type = ENTITY_DEFINITIONS[entity_name]["type"]
            else:
                # Infer from data
                values = df[col].dropna()
                if len(values) == 0:
                    entity_type = "unknown"
                elif set(values.unique()).issubset({0, 1, 0.0, 1.0}):
                    entity_type = "binary"
                elif values.dtype in ['int64', 'float64'] and values.max() > 1:
                    # Check if categorical (small set of integers) or numeric
                    unique_count = len(values.unique())
                    if unique_count <= 10 and all(v == int(v) for v in values):
                        entity_type = "categorical"
                    else:
                        entity_type = "numeric"
                else:
                    entity_type = "numeric"
            
            entity_info = {
                'type': entity_type,
                'value_col': col,
                'gt_col': f"{entity_name}_ground_truth",
            }
            if entity_type == "binary_with_severity":
                entity_info['severity_gt_col'] = f"{entity_name}_severity_ground_truth"
            entities[entity_name] = entity_info
    
    return entities


def wrap_text(text: str, width: int = 80) -> str:
    words = text.split()
    lines = []
    current_line = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) + 1 <= width:
            current_line.append(word)
            current_length += len(word) + 1
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word]
            current_length = len(word)
    
    if current_line:
        lines.append(' '.join(current_line))
    
    return '\n'.join(lines)


# =============================================================================
# ANNOTATION INTERFACE
# =============================================================================

class CLIAnnotator:
    """Command-line interface for expert annotation of categorical data."""
    
    def __init__(self, input_path: str, output_path: str, text_column: str = 'text'):
        self.input_path = input_path
        self.output_path = output_path
        self.text_column = text_column
        self.df = None
        self.entities = {}
        
    def load_data(self):
        print(f"Loading data from: {self.input_path}")
        self.df = pd.read_csv(self.input_path)
        self.entities = get_entity_columns(self.df)
        
        # Initialize ground truth columns
        for entity_name, entity_info in self.entities.items():
            gt_col = entity_info['gt_col']
            if gt_col not in self.df.columns:
                self.df[gt_col] = np.nan
            if entity_info.get('type') == 'binary_with_severity':
                sev_gt_col = entity_info.get('severity_gt_col', f"{entity_name}_severity_ground_truth")
                if sev_gt_col not in self.df.columns:
                    self.df[sev_gt_col] = np.nan
        
        print(f"Loaded {len(self.df)} records")
        print(f"Entities detected:")
        for name, info in self.entities.items():
            print(f"  - {name}: {info['type']}")
    
    def display_record(self, idx: int):
        row = self.df.iloc[idx]
        
        print("\n" + "=" * 80)
        print(f"RECORD {idx + 1} of {len(self.df)}")
        print("=" * 80)
        
        if 'patient_id' in self.df.columns:
            print(f"Patient ID: {row.get('patient_id', 'N/A')}")
        if 'date' in self.df.columns:
            print(f"Date: {row.get('date', 'N/A')}")
        
        print("-" * 80)
        print("CLINICAL TEXT:")
        print("-" * 80)
        
        text = str(row.get(self.text_column, ''))[:2000]  # Truncate for display
        print(wrap_text(text, width=78))
        
        print("-" * 80)
        print("LLM EXTRACTIONS:")
        print("-" * 80)
        
        for entity_name, entity_info in self.entities.items():
            value_col = entity_info['value_col']
            summary_col = f"{entity_name}_summary"
            gt_col = entity_info['gt_col']
            entity_type = entity_info['type']
            
            pred = row.get(value_col, 'N/A')
            summary = row.get(summary_col, '') if summary_col in self.df.columns else ''
            gt = row.get(gt_col, np.nan)
            
            # For categorical, show label if available
            label_col = f"{entity_name}_label"
            severity_col = f"{entity_name}_severity_label"
            if entity_type == "binary_with_severity":
                sev_label = row.get(severity_col, '') if severity_col in self.df.columns else ''
                pred_display = f"{pred}" + (f" ({sev_label})" if sev_label else "")
                sev_gt_col = entity_info.get('severity_gt_col', f"{entity_name}_severity_ground_truth")
                sev_gt = row.get(sev_gt_col, np.nan)
                gt_display = "[Not annotated]" if pd.isna(gt) else (
                    f"[GT: {gt}, severity={sev_gt}]" if not pd.isna(sev_gt) else f"[GT: {gt}, severity=?]"
                )
            elif label_col in self.df.columns:
                label = row.get(label_col, '')
                pred_display = f"{pred} ({label})" if label else str(pred)
                gt_display = f"[GT: {gt}]" if not pd.isna(gt) else "[Not annotated]"
            else:
                pred_display = str(pred)
                gt_display = f"[GT: {gt}]" if not pd.isna(gt) else "[Not annotated]"
            
            if entity_type == "binary_with_severity":
                sev_gt_col = entity_info.get('severity_gt_col', f"{entity_name}_severity_ground_truth")
                sev_gt = row.get(sev_gt_col, np.nan)
                both_done = not pd.isna(gt) and (int(gt) == 0 or not pd.isna(sev_gt))
                status = "✓" if both_done else " "
            else:
                status = "✓" if not pd.isna(gt) else " "
            
            print(f"\n  [{status}] {entity_name.upper()} ({entity_type})")
            print(f"      LLM Value: {pred_display} {gt_display}")
            if summary:
                print(f"      Rationale: {str(summary)[:200]}")
            
            # Show valid options for categorical
            if entity_type == "categorical" and entity_name in ENTITY_DEFINITIONS:
                categories = ENTITY_DEFINITIONS[entity_name].get("categories", {})
                if categories:
                    print(f"      Valid codes: {list(categories.keys())}")
    
    def annotate_record(self, idx: int) -> str:
        row = self.df.iloc[idx]
        
        for entity_name, entity_info in self.entities.items():
            gt_col = entity_info['gt_col']
            value_col = entity_info['value_col']
            entity_type = entity_info['type']
            
            # Skip if already fully annotated
            if entity_type == "binary_with_severity":
                sev_gt_col = entity_info.get('severity_gt_col', f"{entity_name}_severity_ground_truth")
                gt_val = row.get(gt_col, np.nan)
                sev_gt_val = row.get(sev_gt_col, np.nan)
                if not pd.isna(gt_val) and (int(gt_val) == 0 or not pd.isna(sev_gt_val)):
                    continue  # Fully annotated
            elif not pd.isna(row[gt_col]):
                continue
            
            pred = row.get(value_col, 'N/A')
            
            print(f"\n  ENTITY: {entity_name.upper()} ({entity_type})")
            print(f"  LLM Value: {pred}")
            
            # Show options based on type
            if entity_type == "binary":
                print("\n  Enter ground truth:")
                print("    [1] Present")
                print("    [0] Absent")
                print("    [n] Null/Cannot determine")
                print("    [s] Skip | [b] Back | [q] Save & quit")
                
                valid_inputs = ['0', '1', 'n', 's', 'b', 'q']
                
            elif entity_type == "numeric":
                print("\n  Enter ground truth (numeric value):")
                print("    Enter a number, 'n' for null, 's' to skip, 'b' for back, 'q' to quit")
                valid_inputs = None  # Accept any number
                
            elif entity_type == "categorical":
                if entity_name in ENTITY_DEFINITIONS:
                    categories = ENTITY_DEFINITIONS[entity_name].get("categories", {})
                    print("\n  Enter ground truth (category code):")
                    for code, label in categories.items():
                        print(f"    [{code}] {label}")
                    print("    [n] Null/Cannot determine")
                    print("    [s] Skip | [b] Back | [q] Save & quit")
                    valid_inputs = [str(k) for k in categories.keys()] + ['n', 's', 'b', 'q']
                else:
                    print("\n  Enter category code, 'n' for null, 's' to skip:")
                    valid_inputs = None
            
            elif entity_type == "binary_with_severity":
                sev_gt_col = entity_info.get('severity_gt_col', f"{entity_name}_severity_ground_truth")
                severity_cats = ENTITY_DEFINITIONS.get(entity_name, {}).get("severity_categories", {1: "mild", 2: "severe"})
                valid_inputs = ['0', '1', 'n', 's', 'b', 'q']  # Initial step 1
            
            while True:
                if entity_type == "binary_with_severity":
                    gt_val = self.df.loc[idx, gt_col] if gt_col in self.df.columns else np.nan
                    sev_gt_val = self.df.loc[idx, sev_gt_col] if sev_gt_col in self.df.columns else np.nan
                    if pd.isna(gt_val):
                        print("\n  Step 1 - Enter presence:")
                        print("    [1] Present")
                        print("    [0] Absent")
                        print("    [n] Null/Cannot determine")
                        print("    [s] Skip | [b] Back | [q] Save & quit")
                        valid_inputs = ['0', '1', 'n', 's', 'b', 'q']
                    else:
                        print("\n  Step 2 - Enter severity (symptom is present):")
                        for code, label in severity_cats.items():
                            print(f"    [{code}] {label}")
                        print("    [n] Null/Cannot determine")
                        print("    [s] Skip | [b] Back | [q] Save & quit")
                        valid_inputs = [str(k) for k in severity_cats.keys()] + ['n', 's', 'b', 'q']
                
                choice = input("  Your choice: ").strip().lower()
                
                if choice == 's':
                    break
                elif choice == 'b':
                    return 'back'
                elif choice == 'q':
                    return 'quit'
                elif choice == 'n':
                    if entity_type == "binary_with_severity":
                        gt_val = self.df.loc[idx, gt_col] if gt_col in self.df.columns else np.nan
                        if pd.isna(gt_val):
                            self.df.loc[idx, gt_col] = np.nan
                        else:
                            self.df.loc[idx, sev_gt_col] = np.nan
                    else:
                        self.df.loc[idx, gt_col] = np.nan
                    break
                elif entity_type == "numeric":
                    try:
                        value = float(choice)
                        self.df.loc[idx, gt_col] = value
                        break
                    except ValueError:
                        print("  Invalid number. Please try again.")
                elif entity_type == "binary_with_severity" and valid_inputs and choice in valid_inputs:
                    gt_val = self.df.loc[idx, gt_col] if gt_col in self.df.columns else np.nan
                    if pd.isna(gt_val):
                        self.df.loc[idx, gt_col] = int(choice)
                        if int(choice) == 0:
                            break
                    else:
                        self.df.loc[idx, sev_gt_col] = int(choice)
                        break
                elif valid_inputs and choice in valid_inputs:
                    if entity_type == "binary":
                        self.df.loc[idx, gt_col] = int(choice)
                    elif entity_type == "categorical":
                        self.df.loc[idx, gt_col] = int(choice)
                    break
                else:
                    print(f"  Invalid choice. Valid options: {valid_inputs}")
        
        return 'continue'
    
    def save_progress(self):
        self.df.to_csv(self.output_path, index=False, encoding='utf-8')
        print(f"\nProgress saved to: {self.output_path}")
    
    def run(self):
        self.load_data()
        
        print("\nStarting annotation session...")
        print("(Progress is auto-saved after each record)")
        
        current_idx = 0
        
        while current_idx < len(self.df):
            self.display_record(current_idx)
            result = self.annotate_record(current_idx)
            
            if result == 'quit':
                self.save_progress()
                print("\nSession ended.")
                return
            elif result == 'back':
                if current_idx > 0:
                    current_idx -= 1
                continue
            else:
                self.save_progress()
                current_idx += 1
        
        print("\n" + "=" * 80)
        print("ANNOTATION COMPLETE!")
        print("=" * 80)


# =============================================================================
# PERFORMANCE METRICS
# =============================================================================

class PerformanceAnalyzer:
    """Calculate performance metrics for all entity types."""
    
    def __init__(self, input_path: str, output_dir: str = './validation_reports'):
        self.input_path = input_path
        self.output_dir = output_dir
        self.df = None
        self.entities = {}
        self.results = {}
    
    def load_data(self):
        print(f"Loading annotated data from: {self.input_path}")
        self.df = pd.read_csv(self.input_path)
        self.entities = get_entity_columns(self.df)
        print(f"Entities found: {list(self.entities.keys())}")
    
    def calculate_binary_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Calculate metrics for binary classification."""
        metrics = {
            'n_samples': len(y_true),
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'cohen_kappa': cohen_kappa_score(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        }
        return metrics
    
    def calculate_numeric_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Calculate metrics for numeric predictions."""
        # Filter out nulls
        mask = ~(pd.isna(y_true) | pd.isna(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return {'n_samples': 0, 'error': 'No valid samples'}
        
        metrics = {
            'n_samples': len(y_true),
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'exact_match': (y_true == y_pred).mean(),
            'within_1': (np.abs(y_true - y_pred) <= 1).mean(),
            'correlation': np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else np.nan,
        }
        return metrics
    
    def calculate_categorical_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                       categories: Dict = None) -> Dict:
        """Calculate metrics for multi-class categorical classification."""
        # Filter out nulls
        mask = ~(pd.isna(y_true) | pd.isna(y_pred))
        y_true = y_true[mask].astype(int)
        y_pred = y_pred[mask].astype(int)
        
        if len(y_true) == 0:
            return {'n_samples': 0, 'error': 'No valid samples'}
        
        labels = sorted(set(y_true) | set(y_pred))
        
        metrics = {
            'n_samples': len(y_true),
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'cohen_kappa': cohen_kappa_score(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
            'labels': labels,
            'per_class': {},
        }
        
        # Per-class metrics
        for label in labels:
            y_true_binary = (y_true == label).astype(int)
            y_pred_binary = (y_pred == label).astype(int)
            
            label_name = categories.get(label, str(label)) if categories else str(label)
            metrics['per_class'][label] = {
                'label_name': label_name,
                'precision': precision_score(y_true_binary, y_pred_binary, zero_division=0),
                'recall': recall_score(y_true_binary, y_pred_binary, zero_division=0),
                'f1': f1_score(y_true_binary, y_pred_binary, zero_division=0),
                'support': int(y_true_binary.sum()),
            }
        
        return metrics
    
    def calculate_binary_with_severity_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray,
        y_sev_true: np.ndarray, y_sev_pred: np.ndarray,
        severity_categories: Dict = None
    ) -> Dict:
        """Calculate metrics for binary presence + severity (on positive cases only)."""
        metrics = {'entity_type': 'binary_with_severity'}
        # Binary metrics (presence)
        mask_bin = ~(pd.isna(y_true) | pd.isna(y_pred))
        if mask_bin.sum() == 0:
            return {'n_samples': 0, 'error': 'No valid samples', **metrics}
        yt_bin = y_true[mask_bin].astype(int)
        yp_bin = y_pred[mask_bin].astype(int)
        metrics['binary'] = {
            'n_samples': int(mask_bin.sum()),
            'accuracy': accuracy_score(yt_bin, yp_bin),
            'precision': precision_score(yt_bin, yp_bin, zero_division=0),
            'recall': recall_score(yt_bin, yp_bin, zero_division=0),
            'f1': f1_score(yt_bin, yp_bin, zero_division=0),
            'cohen_kappa': cohen_kappa_score(yt_bin, yp_bin),
            'confusion_matrix': confusion_matrix(yt_bin, yp_bin).tolist(),
        }
        # Severity metrics (positive cases only)
        mask_pos = (yt_bin == 1) & (yp_bin == 1)
        pos_indices = np.where(mask_bin)[0][mask_pos]
        if len(pos_indices) > 0:
            sev_true = y_sev_true[pos_indices]
            sev_pred = y_sev_pred[pos_indices]
            mask_sev = ~(pd.isna(sev_true) | pd.isna(sev_pred))
            if mask_sev.sum() > 0:
                sev_t = sev_true[mask_sev].astype(int)
                sev_p = sev_pred[mask_sev].astype(int)
                metrics['severity'] = {
                    'n_samples': int(mask_sev.sum()),
                    'accuracy': accuracy_score(sev_t, sev_p),
                    'f1_macro': f1_score(sev_t, sev_p, average='macro', zero_division=0),
                    'cohen_kappa': cohen_kappa_score(sev_t, sev_p),
                }
                if severity_categories:
                    metrics['severity']['per_class'] = {}
                    for label in sorted(set(sev_t) | set(sev_p)):
                        yt_l = (sev_t == label).astype(int)
                        yp_l = (sev_p == label).astype(int)
                        metrics['severity']['per_class'][label] = {
                            'label_name': severity_categories.get(label, str(label)),
                            'precision': precision_score(yt_l, yp_l, zero_division=0),
                            'recall': recall_score(yt_l, yp_l, zero_division=0),
                            'f1': f1_score(yt_l, yp_l, zero_division=0),
                        }
            else:
                metrics['severity'] = {'n_samples': 0, 'error': 'No severity annotations in positive cases'}
        else:
            metrics['severity'] = {'n_samples': 0, 'error': 'No positive cases (both pred and GT)'}
        return metrics
    
    def calculate_all_metrics(self):
        """Calculate metrics for all entities."""
        self.load_data()
        
        for entity_name, entity_info in self.entities.items():
            value_col = entity_info['value_col']
            gt_col = entity_info['gt_col']
            entity_type = entity_info['type']
            
            if gt_col not in self.df.columns:
                print(f"  Skipping {entity_name}: no ground truth column")
                continue
            
            # Get valid rows
            mask = self.df[gt_col].notna() & self.df[value_col].notna()
            if mask.sum() == 0:
                print(f"  Skipping {entity_name}: no annotated samples")
                continue
            
            y_true = self.df.loc[mask, gt_col].values
            y_pred = self.df.loc[mask, value_col].values
            
            print(f"  Calculating metrics for {entity_name} ({entity_type})...")
            
            if entity_type == "binary":
                metrics = self.calculate_binary_metrics(
                    y_true.astype(int), y_pred.astype(int)
                )
            elif entity_type == "numeric":
                metrics = self.calculate_numeric_metrics(y_true, y_pred)
            elif entity_type == "categorical":
                categories = ENTITY_DEFINITIONS.get(entity_name, {}).get("categories", {})
                metrics = self.calculate_categorical_metrics(y_true, y_pred, categories)
            elif entity_type == "binary_with_severity":
                sev_gt_col = entity_info.get('severity_gt_col', f"{entity_name}_severity_ground_truth")
                severity_col = f"{entity_name}_severity"
                if sev_gt_col not in self.df.columns or severity_col not in self.df.columns:
                    metrics = {'error': 'Missing severity columns'}
                else:
                    y_sev_true = self.df.loc[mask, sev_gt_col].values
                    y_sev_pred = self.df.loc[mask, severity_col].values
                    severity_cats = ENTITY_DEFINITIONS.get(entity_name, {}).get("severity_categories", {})
                    metrics = self.calculate_binary_with_severity_metrics(
                        y_true, y_pred, y_sev_true, y_sev_pred, severity_cats
                    )
            else:
                metrics = {'error': f'Unknown type: {entity_type}'}
            
            metrics['entity_type'] = entity_type
            self.results[entity_name] = metrics
        
        return self.results
    
    def print_report(self):
        """Print formatted performance report."""
        if not self.results:
            print("No results. Run calculate_all_metrics() first.")
            return
        
        print("\n" + "=" * 100)
        print("PERFORMANCE VALIDATION REPORT - SAMPO")
        print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 100)
        
        for entity_name, metrics in self.results.items():
            entity_type = metrics.get('entity_type', 'unknown')
            
            print(f"\n{'─' * 100}")
            print(f"ENTITY: {entity_name.upper()} (type: {entity_type})")
            print(f"{'─' * 100}")
            
            if 'error' in metrics:
                print(f"  Error: {metrics['error']}")
                continue
            
            if entity_type == "binary_with_severity":
                print(f"  Binary samples: {metrics['binary']['n_samples']}")
                print(f"  Binary Accuracy:  {metrics['binary']['accuracy']:.3f}")
                print(f"  Binary Precision: {metrics['binary']['precision']:.3f}")
                print(f"  Binary Recall:    {metrics['binary']['recall']:.3f}")
                print(f"  Binary F1:        {metrics['binary']['f1']:.3f}")
                print(f"  Binary Kappa:     {metrics['binary']['cohen_kappa']:.3f}")
                cm = np.array(metrics['binary']['confusion_matrix'])
                print(f"\n  Binary Confusion Matrix:")
                print(f"                 Predicted")
                print(f"                 Neg    Pos")
                print(f"    Actual Neg  {cm[0,0]:>5}  {cm[0,1]:>5}")
                print(f"           Pos  {cm[1,0]:>5}  {cm[1,1]:>5}")
                if 'severity' in metrics and metrics['severity'].get('n_samples', 0) > 0:
                    print(f"\n  Severity (positive cases only): n={metrics['severity']['n_samples']}")
                    print(f"  Severity Accuracy: {metrics['severity']['accuracy']:.3f}")
                    print(f"  Severity F1 (macro): {metrics['severity']['f1_macro']:.3f}")
                    if 'per_class' in metrics['severity']:
                        print(f"  Per-class:")
                        for label, pm in metrics['severity']['per_class'].items():
                            print(f"    {pm['label_name']}: P={pm['precision']:.3f} R={pm['recall']:.3f} F1={pm['f1']:.3f}")
                elif 'severity' in metrics and metrics['severity'].get('error'):
                    print(f"\n  Severity: {metrics['severity']['error']}")
                continue
            
            print(f"  Samples: {metrics['n_samples']}")
            
            if entity_type == "binary":
                print(f"  Accuracy:  {metrics['accuracy']:.3f}")
                print(f"  Precision: {metrics['precision']:.3f}")
                print(f"  Recall:    {metrics['recall']:.3f}")
                print(f"  F1 Score:  {metrics['f1']:.3f}")
                print(f"  Kappa:     {metrics['cohen_kappa']:.3f}")
                
                cm = np.array(metrics['confusion_matrix'])
                print(f"\n  Confusion Matrix:")
                print(f"                 Predicted")
                print(f"                 Neg    Pos")
                print(f"    Actual Neg  {cm[0,0]:>5}  {cm[0,1]:>5}")
                print(f"           Pos  {cm[1,0]:>5}  {cm[1,1]:>5}")
                
            elif entity_type == "numeric":
                print(f"  MAE:          {metrics['mae']:.3f}")
                print(f"  RMSE:         {metrics['rmse']:.3f}")
                print(f"  Exact Match:  {metrics['exact_match']:.1%}")
                print(f"  Within ±1:    {metrics['within_1']:.1%}")
                if not np.isnan(metrics['correlation']):
                    print(f"  Correlation:  {metrics['correlation']:.3f}")
                    
            elif entity_type == "categorical":
                print(f"  Accuracy:     {metrics['accuracy']:.3f}")
                print(f"  F1 (macro):   {metrics['f1_macro']:.3f}")
                print(f"  F1 (weighted):{metrics['f1_weighted']:.3f}")
                print(f"  Kappa:        {metrics['cohen_kappa']:.3f}")
                
                print(f"\n  Per-class metrics:")
                print(f"  {'Class':<40} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Support':>8}")
                print(f"  {'-'*72}")
                for label, class_metrics in metrics['per_class'].items():
                    name = class_metrics['label_name'][:38]
                    print(f"  {name:<40} {class_metrics['precision']:>8.3f} "
                          f"{class_metrics['recall']:>8.3f} {class_metrics['f1']:>8.3f} "
                          f"{class_metrics['support']:>8}")
                
                print(f"\n  Confusion Matrix (rows=actual, cols=predicted):")
                labels = metrics['labels']
                cm = np.array(metrics['confusion_matrix'])
                
                # Header
                header = "         " + " ".join([f"{l:>6}" for l in labels])
                print(f"  {header}")
                
                # Rows
                for i, label in enumerate(labels):
                    row_str = " ".join([f"{cm[i,j]:>6}" for j in range(len(labels))])
                    print(f"  {label:>6}   {row_str}")
    
    def save_report(self):
        """Save reports to files."""
        os.makedirs(self.output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        
        # JSON report
        json_path = os.path.join(self.output_dir, f'validation_sampo_{timestamp}.json')
        
        # Recursively sanitize for JSON: convert numpy types and ensure dict keys are JSON-serializable
        def sanitize(obj):
            if isinstance(obj, dict):
                return {
                    int(k) if isinstance(k, (np.integer, np.int64)) else k: sanitize(v)
                    for k, v in obj.items()
                }
            elif isinstance(obj, (list, tuple)):
                return [sanitize(x) for x in obj]
            elif isinstance(obj, (np.integer, np.int64)):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(sanitize(self.results), f, indent=2)
        print(f"\nJSON report saved to: {json_path}")
        
        # Text report
        txt_path = os.path.join(self.output_dir, f'validation_sampo_{timestamp}.txt')
        import io
        from contextlib import redirect_stdout
        
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.print_report()
        
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(buffer.getvalue())
        print(f"Text report saved to: {txt_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Clinical Validation Tool (SAMPO)'
    )
    
    subparsers = parser.add_subparsers(dest='command')
    
    # Annotate
    annotate_parser = subparsers.add_parser('annotate')
    annotate_parser.add_argument('--input', '-i', required=True)
    annotate_parser.add_argument('--output', '-o', required=True)
    annotate_parser.add_argument('--text-column', default='text')
    
    # Metrics
    metrics_parser = subparsers.add_parser('metrics')
    metrics_parser.add_argument('--input', '-i', required=True)
    metrics_parser.add_argument('--output-dir', '-o', default='./validation_reports')
    
    args = parser.parse_args()
    
    if args.command == 'annotate':
        annotator = CLIAnnotator(args.input, args.output, args.text_column)
        annotator.run()
    elif args.command == 'metrics':
        analyzer = PerformanceAnalyzer(args.input, args.output_dir)
        analyzer.calculate_all_metrics()
        analyzer.print_report()
        analyzer.save_report()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
