"""Replay the original buffered stream; verify exact selected rows and record first rejection reasons."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import json
import dpo_experiment as original
from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'outputs/local_results'
OUT = ROOT / 'outputs/revision_results'


def main():
    config = json.loads((SOURCE / 'config.json').read_text())
    saved = json.loads((SOURCE / 'data.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(original.MODEL, revision=config['model_revision'])
    tokenizer.pad_token = tokenizer.eos_token
    source = load_dataset(original.DATASET, split='train', revision=config['dataset_revision'], streaming=True)
    source = source.shuffle(seed=2026, buffer_size=5000)
    rows, manifest, seen, counts = [], [], set(), Counter()
    iterator = iter(source)
    for inspected, row in enumerate(iterator, 1):
        chosen, rejected = row['chosen'], row['rejected']
        assert math.isfinite(row['score_chosen']) and math.isfinite(row['score_rejected'])
        reason = None
        if row['score_chosen'] <= row['score_rejected']:
            reason = 'score_not_strictly_higher'
        elif len(chosen) < 2 or chosen[:-1] != rejected[:-1]:
            reason = 'context_mismatch_or_short_conversation'
        elif chosen[-1]['role'] != 'assistant' or rejected[-1]['role'] != 'assistant':
            reason = 'final_role_not_assistant'
        else:
            prompt = tokenizer.apply_chat_template(chosen[:-1], tokenize=False, add_generation_prompt=True)
            preferred, dispreferred = chosen[-1]['content'], rejected[-1]['content']
            if not preferred.strip() or not dispreferred.strip() or preferred == dispreferred:
                reason = 'empty_or_identical_answers'
            else:
                prompt_length = len(tokenizer(prompt, add_special_tokens=False)['input_ids'])
                completion_lengths = [len(tokenizer(x, add_special_tokens=False)['input_ids'])
                                      for x in (preferred, dispreferred)]
                if prompt_length > 128:
                    reason = 'prompt_over_128_tokens'
                elif max(completion_lengths) + prompt_length + 1 > 384:
                    reason = 'sequence_over_384_tokens'
                else:
                    digest = hashlib.sha256(prompt.encode()).hexdigest()
                    if digest in seen:
                        reason = 'duplicate_accepted_prompt'
        if reason:
            counts[reason] += 1
            continue
        seen.add(digest)
        rows.append({'prompt': prompt, 'chosen': preferred, 'rejected': dispreferred, 'prompt_sha256': digest})
        manifest.append({'stream_position_1based': inspected, 'accepted_rank_1based': len(rows),
                         'prompt_sha256': digest, 'split': 'validation' if len(rows) <= 256 else 'train',
                         'prompt_tokens': prompt_length, 'chosen_tokens': completion_lengths[0],
                         'rejected_tokens': completion_lengths[1]})
        if len(rows) == 2256:
            break
    iterator.close()
    assert inspected == saved['inspected'] == 9338
    assert rows == saved['validation'] + saved['train'], 'Replay differs from original!'
    assert sum(counts.values()) + len(rows) == inspected
    OUT.mkdir(parents=True, exist_ok=True)
    original.save_json(OUT / 'selection_manifest.json', manifest)
    original.save_json(OUT / 'selection_audit.json', {
        'verified_exact_replay': True, 'inspected': inspected, 'accepted': len(rows),
        'rejected_first_failure': dict(counts), 'validation': 256, 'train': 2000,
        'source_dataset_revision': config['dataset_revision'], 'shuffle_seed': 2026,
        'shuffle_buffer_size': 5000, 'split_rule': 'first 256 accepted to validation; next 2000 to train',
        'source_data_sha256': hashlib.sha256((SOURCE / 'data.json').read_bytes()).hexdigest(),
        'all_inspected_scores_finite': True,
    })
    print(json.dumps(dict(counts), indent=2), flush=True)


if __name__ == '__main__':
    main()
