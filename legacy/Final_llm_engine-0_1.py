#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Primary-cohort legacy engine, corrected for release (not an executed snapshot).

Derived from the supplied 2025-12-05 notebook export by Juha E. A. Knuuttila;
clinical validation: Jussi V Leinonen. Manuscript authors: see ../CITATION.cff.
See README.md in this directory for provenance and behaviour-changing fixes.
No inference, model loading or file access occurs on import.
"""
import argparse
from datetime import datetime
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_checks import encode_batch, require_gpu_model

symptoms = [
    "hemiparesis",
    "stroke",
    "headache",
    "seizure",
    "vasculopathy",
    "child"
]


symptom_descriptions = {'hemiparesis': 'Only one sided motory related symptoms (fatigue or weakness or paralysis or '
                'spasticity on one side of the body or face), Include transient, persistent, '
                'partial, or complete symptoms. Do not include sensory manifestations without '
                'motor deficit. Consider only if these symptoms are described as present during, '
                'just prior to, or as the reason for this healthcare visit. Do not include '
                'symptoms from unrelated or remote past events.',
 'stroke': 'Only confirmed events, or events with implying radiological evidence (confirmed or '
           'suspected ischemic lesion on CT or MRI). Include acute and subacute events. Exclude '
           'suspected strokes without supporting imaging evidence. Consider only if the stroke is '
           'related to this healthcare visit (e.g., acute presentation, recent treatment, or '
           'findings during this encounter). Do not include strokes from unrelated or remote past '
           'events.',
 'headache': 'Include transient, persistent, acute or subacute events or pain in the head. Exclude '
             'if headache is only suspected based on other symptoms (e.g., nausea without pain). '
             'Include headache if it is described as present before arrival, upon arrival, or at '
             'any time during this healthcare encounter, as long as it is related to the reason '
             'for the visit or is noted as a current or recent problem in any part of the '
             'narrative. Do not include headaches from unrelated or remote past events.',
 'seizure': 'epileptic type, motor symptoms, can be confirmed by EEG although not needed, seizure '
            'needs to be connected to current health care event. Use only information stated in '
            'the record.',
 'vasculopathy': 'Consider vasculopathy as a desease affecting the blood vessels, specifically '
                 'linked to cerebrovascular incidents. Include vasculopathy conditions that might '
                 'have caused the stroke or ischemic events, but exclude findings that indirectly '
                 'hint that there might have been vascular problems. Exclude cases where vascular '
                 'changes are incidental findings without clinical correlation to the cause of the '
                 'stroke or acute event. Focus on acute presentations, imaging results, and '
                 'clinical assessments that explicitly connect vascular pathology to neurological '
                 'deficits. include RCVS (Reversible Cerebral Vasoconstriction Syndrome). Use only '
                 'information stated in the record.',
 'child': 'Determine if the patient is under 18 years of age (age #5# < 18 #S# years) at the time '
          'of the medical record or service. Include if age is explicitly stated or calculated '
          'from Date of Birth as under 18, or if strong contextual evidence (e.g., pediatric '
          'terminology, current school enrollment, care in pediatric-specific settings/by '
          'pediatric specialists, active parental/guardian involvement for this encounter) clearly '
          'indicates childhood. Exclude if the patient is 18 years or older (age #$# \\ge 18 #$# '
          'years) for the current encounter, focusing solely on their status during this specific '
          'healthcare event and not historical pediatric status if now an adult.'}


PROMPT_TEMPLATE = """
You are a clinical assistant.
 
Given the following clinical records, determine whether "{symptom}" is or was present.
 
Apply these criteria for "{symptom}":
{description}
 
Do not make predictions or assumptions.
 
Respond ONLY with this exact JSON format:
{{"symptom": 1, "summary": <supporting_summary>}} ← if the symptom is present, was present, or is clearly described
{{"symptom": 0, "summary": <supporting_summary>}} ← if the symptom is not present, was not present, or is not described
 
The "summary" should briefly explain the evidence from the statement that supports your answer.
 
Doctor's note: "{statement}"
"""


def preprocess_text(text):
    """Clean and preprocess text for better comparison."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def split_and_clean_paragraphs(text):
    """Retain long paragraphs and group preceding short fragments (release fix)."""
    raw = [p.strip() for p in re.split(r'[\r\n]+', text) if p.strip()]
    raw = [p for p in raw if not re.fullmatch(r'[-#\s]+', p)]
    cleaned, buffer = [], []
    for paragraph in raw:
        if len(paragraph) < 71:
            buffer.append(paragraph)
        else:
            if buffer:
                cleaned.append('\u00a7appended\u00a7'.join(buffer))
                buffer = []
            cleaned.append(paragraph)
    if buffer:
        cleaned.append('\u00a7appended\u00a7'.join(buffer))
    return cleaned


def remove_paragraph_duplicates(text, similarity_threshold=0.85):
    paragraphs = split_and_clean_paragraphs(text)
    preprocessed_paragraphs = [preprocess_text(p) for p in paragraphs]
    if not preprocessed_paragraphs:
        return ''
        
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import TfidfVectorizer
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
            
        similar_indices = [j for j in range(len(paragraphs))
                           if i != j and j not in seen_indices and similarity_matrix[i][j] > similarity_threshold]
            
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


def process_dataframe(df, column='merkinnan_teksti', similarity_threshold=0.85):
    """Process given column in DataFrame, preserving original in <column>_orig."""
    if column not in df.columns:
        raise ValueError(f"Input DataFrame must contain a '{column}' column")
        
    df = df.copy()
    orig_col = f"{column}_orig"
    df[orig_col] = df[column]
    df[column] = df[column].apply(
        lambda x: remove_paragraph_duplicates(str(x), similarity_threshold)
    )
    return df


def build_prompt(statement, symptom):
    description = symptom_descriptions[symptom]
    return PROMPT_TEMPLATE.format(
        symptom=symptom,
        description=description,
        statement=statement
    )


def extract_last_json_object(text):
    '''
    Retain the historical last-object regex, applied to generated tokens only.
    '''
    matches = re.findall(r'\{[\s\S]*?\}', text)
    return matches[-1] if matches else None


def get_validated_response_batch(prompts, temper=0.5, batch_size=6, maxNewTokens = 500, max_failedInRow=5, max_retries=25):
    from pydantic import BaseModel, ValidationError
    from typing import Literal

    class SymptomResponse(BaseModel):
        symptom: Literal[0, 1]
        summary: str

    total_items = len(prompts)
    results = [(None, "", "failed") for _ in prompts]
    pending_indices = list(range(total_items))
    for k in range(max_retries):
        if not pending_indices: # Early termination if all done
            logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')}, All {total_items} items completed after {k} iterations")
            print(f"All {total_items} items completed after {k} iterations")
            break
            
        success_count = total_items - len(pending_indices)
        logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')}, Iteration {k}: {success_count}/{total_items} complete, processing {len(pending_indices)} remaining")
        print(f"Iteration {k}: {success_count}/{total_items} complete, processing {len(pending_indices)} remaining")
        
        # Process only pending items in batches
        new_successful = [] # Track newly successful items in this iteration
        
        if k > 0:
            if success_count == success_ite:
                no_progress += 1
            else:
                no_progress = 0
        else:
            no_progress = 0

        print(f"Attempt {k+1}, success_count={success_count}, no_progress={no_progress}")
        logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')}, Iteration {k}: Attempt {k+1}, success_count={success_count}, no_progress={no_progress}")

        if no_progress >= max_failedInRow:
            print(f"Stopping early: no progress for {max_failedInRow} consecutive attempts.")
            logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')}, Iteration {k}: Stopping early: no progress for {max_failedInRow} consecutive attempts.")
            break

        success_ite = success_count
        
        for i in range(0, len(pending_indices), batch_size):
            batch_indices = pending_indices[i:i + batch_size]
            
            # Skip if batch is empty (shouldn't happen, but safety check)
            if not batch_indices:
                continue
                
            batch_prompts = [prompts[idx] for idx in batch_indices]
            
            # Additional safety check for empty prompts
            if not batch_prompts:
                continue
                
            inputs = encode_batch(tokenizer, model, batch_prompts, maxNewTokens)
            try:
                outputs = model.generate(**inputs, max_new_tokens=maxNewTokens, temperature=temper, do_sample=True)
                decoded_batch = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                # Process results
                for j, decoded in enumerate(decoded_batch):
                    original_idx = batch_indices[j]
                    try:
                        json_str = extract_last_json_object(decoded)
                        if not json_str:
                            continue
                        parsed = json.loads(json_str)
                        if not isinstance(parsed, dict):
                            raise ValueError('Invalid binary response schema')
                        validated = SymptomResponse(**parsed)
                        results[original_idx] = (int(validated.symptom), validated.summary, 'success')
                        new_successful.append(original_idx)
                    except (json.JSONDecodeError, ValidationError, ValueError, KeyError) as e:
                        continue # Keep trying in next iteration
                        
            except Exception as e:
                logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')}, Error processing batch: {type(e).__name__}")
                print(f"Error processing batch: {type(e).__name__}")
                continue
                
            # Clean up GPU memory after each batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        # Update pending indices by removing successful ones
        pending_indices = [idx for idx in pending_indices if idx not in new_successful]
        
        if new_successful:
            logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')},  → {len(new_successful)} new successful results in iteration {k}")
            print(f"  → {len(new_successful)} new successful results in iteration {k}")
            
    final_success_count = total_items - len(pending_indices)
    logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')}, Final results: {final_success_count}/{total_items} successful")
    print(f"Final results: {final_success_count}/{total_items} successful")
    
    # For any remaining failed items, you might want to log them
    if pending_indices:
        logging.info(f"{timestamp}, {datetime.now().strftime('%Y%m%d%H%M%S')}, Warning: {len(pending_indices)} items failed after {max_retries} retries")
        print(f"Warning: {len(pending_indices)} items failed after {max_retries} retries")
        
    return results


MODEL_SETTINGS = {
    'medgemma-27b-text-it': {'batch_size': 4, 'dtype': 'bfloat16', 'device_map': 'cuda:0', 'attention': 'flash_attention_2'},
    'DeepSeek-R1-Distill-Qwen-32B': {'batch_size': 4, 'dtype': 'float16', 'device_map': 'auto', 'attention': None},
    'gpt-oss-20b': {'batch_size': 1, 'dtype': 'auto', 'device_map': 'auto', 'attention': 'eager'},
}


def output_filename(model_key, repetition, temperature):
    return f'{model_key}_repeat{repetition:02d}_temp{round(temperature * 100):03d}.csv'


def collect_report(args, settings):
    """Record selected settings, not arbitrary environment variables or patient data."""
    packages = {}
    for name in ('torch', 'transformers', 'pandas', 'scikit-learn', 'accelerate', 'pydantic'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = 'not installed'
    return {
        'release_kind': 'corrected legacy; not original executed snapshot',
        'engine_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'model': args.model, 'settings': settings, 'packages': packages,
        'python': platform.python_version(), 'platform': platform.platform(),
        'temperatures': args.temperatures, 'repeats': args.repeats,
        'seed': args.seed, 'max_new_tokens': args.max_new_tokens,
        'max_retries': args.max_retries, 'max_failed_in_row': args.max_failed_in_row,
        'targets': args.targets, 'deduplication_threshold': 0.7,
        'torch_cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() else None,
        'generation_config': model.generation_config.to_dict(),
    }


def main():
    global torch, model, tokenizer, timestamp
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=list(MODEL_SETTINGS), required=True)
    parser.add_argument('--model-path', type=Path, required=True, help='Local model directory; no downloads')
    parser.add_argument('--require-gpu', action='store_true', help='Reject offload and unexpected model families')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='Approved sensitive-data location')
    parser.add_argument('--text-column', default='merkinnan_teksti')
    parser.add_argument('--targets', nargs='+', choices=symptoms, default=['hemiparesis', 'stroke', 'headache', 'seizure'])
    parser.add_argument('--temperatures', type=float, nargs='+', default=[0.5, 0.75, 1.0, 1.25, 1.5])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=None, help='Optional reproducibility aid; historical seeds unknown')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--max-new-tokens', type=int, default=500)
    parser.add_argument('--max-retries', type=int, default=25)
    parser.add_argument('--max-failed-in-row', type=int, default=10)
    args = parser.parse_args()
    if any(x <= 0 for x in (args.repeats, args.max_new_tokens, args.max_retries, args.max_failed_in_row)):
        parser.error('Counts must be positive')
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error('Batch size must be positive')
    if not args.temperatures or any(not 0 < t <= 2 or abs(t * 100 - round(t * 100)) > 1e-8 for t in args.temperatures):
        parser.error('Temperatures must be in (0, 2] with at most two decimal places')
    if len(set(args.temperatures)) != len(args.temperatures):
        parser.error('Duplicate temperatures would overwrite outputs')
    if not args.model_path.is_dir() or not args.input.is_file():
        parser.error('Local model directory and input file must exist')

    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

    df = pd.read_csv(args.input, dtype={"patient_id": str})
    if df.empty or args.text_column not in df or not df[args.text_column].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        parser.error('Every input record must have nonempty text')
    df = process_dataframe(df, column=args.text_column, similarity_threshold=0.7)
    df['strlength'] = df[args.text_column].str.len()
    if df['strlength'].eq(0).any():
        parser.error('Preprocessing produced empty text; inspect records within the secure environment')
    df = df.sort_values('strlength', ascending=False)

    os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0'
    os.environ['FLASH_ATTENTION_CUDA_ARCHS'] = '90'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    settings = dict(MODEL_SETTINGS[args.model])
    if args.batch_size is not None:
        settings['batch_size'] = args.batch_size
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    if args.model == 'medgemma-27b-text-it':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
    kwargs = {'device_map': settings['device_map'], 'local_files_only': True,
              'torch_dtype': getattr(torch, settings['dtype']) if settings['dtype'] != 'auto' else 'auto'}
    if settings['attention']:
        kwargs['attn_implementation'] = settings['attention']
    model = AutoModelForCausalLM.from_pretrained(str(args.model_path), **kwargs)
    if args.require_gpu:
        require_gpu_model(model, args.model)
    model.eval()
    if args.seed is not None:
        set_seed(args.seed)
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S%f')
    run_dir = args.output_dir.resolve() / f'legacy_{timestamp}'
    run_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(filename=run_dir / 'run.log', level=logging.INFO, encoding='utf-8')
    (run_dir / 'environment.json').write_text(json.dumps(collect_report(args, settings), indent=2, default=str), encoding='utf-8')
    for repetition in range(1, args.repeats + 1):
        for temperature in args.temperatures:
            result_df = df.copy()
            result_df['repeat'] = repetition
            result_df['temperature'] = temperature
            for symptom in args.targets:
                prompts = [build_prompt(text, symptom) for text in df[args.text_column]]
                results = get_validated_response_batch(
                    prompts, temper=temperature, batch_size=settings['batch_size'],
                    maxNewTokens=args.max_new_tokens, max_failedInRow=args.max_failed_in_row,
                    max_retries=args.max_retries,
                )
                result_df[symptom + '_symptom'] = [r[0] for r in results]
                result_df[symptom + '_summary'] = [r[1] for r in results]
                result_df[symptom + '_status'] = [r[2] for r in results]
            output = run_dir / output_filename(args.model, repetition, temperature)
            result_df.to_csv(output, index=False, encoding='utf-8', mode='x')
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print('Legacy run complete. Outputs include clinical text and must remain protected.')


if __name__ == '__main__':
    main()
