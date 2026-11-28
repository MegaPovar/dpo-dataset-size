"""Fixed-update DPO control and paired validation uncertainty (pinned original inputs).

Run from repository root: work/venv/bin/python outputs/revision_experiment.py
Original results are read-only. Completed control/evaluations are reused on rerun.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import dpo_experiment as original  # sets cache/MPS environment before importing torch
import numpy as np
import torch
from peft import LoraConfig, PeftModel
from scipy.stats import bootstrap, binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'outputs/local_results'
OUT = ROOT / 'outputs/revision_results'
CONFIG = json.loads((SOURCE / 'config.json').read_text())
DATA = json.loads((SOURCE / 'data.json').read_text())
CONTROL = 'pairs_250_repeat_8_seed_42'


def release():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def parameters(directory, training=False):
    return DPOConfig(
        output_dir=str(directory), num_train_epochs=1,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        per_device_eval_batch_size=1, learning_rate=1e-5,
        lr_scheduler_type='constant', warmup_ratio=0,
        beta=.1, loss_type='sigmoid', max_length=384, max_prompt_length=128,
        gradient_checkpointing=False, fp16=False, bf16=False, optim='adamw_torch',
        eval_strategy='no', save_strategy='steps' if training else 'no',
        save_steps=50, save_total_limit=2, logging_steps=10, report_to='none',
        seed=42, data_seed=42, dataloader_num_workers=0,
        remove_unused_columns=False, precompute_ref_log_probs=True,
        precompute_ref_batch_size=4, dataloader_pin_memory=False,
        use_logits_to_keep=True, torch_empty_cache_steps=10,
        disable_dropout=True,
    )


def tokenizer():
    tok = AutoTokenizer.from_pretrained(original.MODEL, revision=CONFIG['model_revision'])
    tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    return tok


def model():
    result = AutoModelForCausalLM.from_pretrained(
        original.MODEL, revision=CONFIG['model_revision'], dtype=torch.float32,
        attn_implementation='eager')
    result.config.use_cache = False
    return result


def train_control():
    run = OUT / CONTROL
    if (run / 'result.json').exists():
        return
    rows = DATA['train'][:250] * 8
    assert len(rows) == 2000 and len({r['prompt_sha256'] for r in rows}) == 250
    manifest = {
        'unique_pairs': 250, 'repetitions': 8, 'presentations': 2000,
        'expected_optimizer_steps': 250, 'seed': 42,
        'source_data_sha256': hashlib.sha256((SOURCE / 'data.json').read_bytes()).hexdigest(),
        'model_revision': CONFIG['model_revision'],
        'dataset_revision': CONFIG['dataset_revision'],
        'comparison': 'original pairs_2000_seed_42 (2000 unique, 2000 presentations, 250 updates)',
        'expansion': 'first 250 source train rows concatenated eight times, then Trainer random sampler',
        'checkpoints': 'every 50 updates, save_total_limit=2; no change to optimization',
    }
    run.mkdir(parents=True, exist_ok=True)
    original.save_json(run / 'protocol.json', manifest)
    set_seed(42)
    tok, base = tokenizer(), model()
    trainer = DPOTrainer(
        model=base, ref_model=None, args=parameters(run, training=True),
        processing_class=tok, train_dataset=original.clean_dataset(rows),
        eval_dataset=original.clean_dataset(DATA['validation']),
        peft_config=LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                              target_modules=['q_proj', 'v_proj'], bias='none',
                              task_type='CAUSAL_LM'))
    started = time.monotonic()
    checkpoints = sorted(run.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
    trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    assert trainer.state.global_step == 250
    metrics = trainer.evaluate()
    trainer.save_model(str(run / 'adapter'))
    tok.save_pretrained(run / 'adapter')
    original.save_json(run / 'metrics.json', metrics)
    original.save_json(run / 'training_log.json', trainer.state.log_history)
    original.save_json(run / 'result.json', {
        **manifest, 'optimizer_steps': trainer.state.global_step,
        'eval_loss': metrics['eval_loss'], 'preference_accuracy': metrics['eval_rewards/accuracies'],
        'seconds_this_invocation': time.monotonic() - started,
    })
    del trainer, base, tok
    release()


def evaluate_adapter(name, adapter, expected):
    target = OUT / 'per_pair' / (name + '.json')
    if target.exists():
        return json.loads(target.read_text())
    print('PER-PAIR EVALUATION', name, flush=True)
    set_seed(42)
    tok = tokenizer()
    base = PeftModel.from_pretrained(model(), str(adapter), is_trainable=False)
    trainer = DPOTrainer(
        model=base, ref_model=None, args=parameters(OUT / 'evaluation_tmp'),
        processing_class=tok, train_dataset=original.clean_dataset(DATA['train'][:1]),
        eval_dataset=original.clean_dataset(DATA['validation']))
    loader = trainer.get_eval_dataloader()
    trainer.model.eval()
    records = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = trainer._prepare_inputs(batch)
            forward = trainer.concatenated_forward(trainer.model, batch)
            chosen, rejected = forward['chosen_logps'], forward['rejected_logps']
            rc, rr = batch['ref_chosen_logps'], batch['ref_rejected_logps']
            losses, cr, rreward = trainer.dpo_loss(chosen, rejected, rc, rr)
            margin = (cr - rreward).item()
            records.append({'prompt_sha256': DATA['validation'][i]['prompt_sha256'],
                            'policy_chosen_logp': chosen.item(), 'policy_rejected_logp': rejected.item(),
                            'ref_chosen_logp': rc.item(), 'ref_rejected_logp': rr.item(),
                            'margin': margin, 'loss': losses.item(), 'correct': int(margin > 0)})
            if (i + 1) % 64 == 0:
                print(name, i + 1, '/ 256', flush=True)
                release()
    loss = float(np.mean([r['loss'] for r in records]))
    accuracy = float(np.mean([r['correct'] for r in records]))
    assert len(records) == 256
    assert abs(loss - expected['eval_loss']) < 2e-5, (name, loss, expected)
    assert accuracy == expected['preference_accuracy'], (name, accuracy, expected)
    result = {'name': name, 'loss': loss, 'accuracy': accuracy,
              'saved_loss_delta': loss - expected['eval_loss'], 'records': records}
    target.parent.mkdir(parents=True, exist_ok=True)
    original.save_json(target, result)
    del trainer, base, tok, loader
    release()
    return result


def contrast(a, b, name):
    assert [r['prompt_sha256'] for r in a['records']] == [r['prompt_sha256'] for r in b['records']]
    answer = {'name': name, 'direction': b['name'] + ' minus ' + a['name']}
    for metric in ('correct', 'loss'):
        differences = np.array([y[metric] - x[metric] for x, y in zip(a['records'], b['records'])])
        estimate = bootstrap((differences,), np.mean, confidence_level=.95,
                             n_resamples=20000, batch=1000, method='percentile',
                             rng=np.random.default_rng(2026))
        answer[metric] = {'difference': float(differences.mean()),
                            'ci95': [float(estimate.confidence_interval.low),
                                     float(estimate.confidence_interval.high)]}
    counts = {'both_correct': 0, 'only_a_correct': 0, 'only_b_correct': 0, 'both_incorrect': 0}
    for x, y in zip(a['records'], b['records']):
        key = ('both_correct' if x['correct'] and y['correct'] else
               'only_a_correct' if x['correct'] else 'only_b_correct' if y['correct'] else 'both_incorrect')
        counts[key] += 1
    n = counts['only_a_correct'] + counts['only_b_correct']
    answer['mcnemar'] = {**counts, 'exact_two_sided_p':
                        float(binomtest(counts['only_b_correct'], n, .5).pvalue) if n else 1.}
    return answer


def analyze():
    originals = json.loads((SOURCE / 'results.json').read_text())
    evaluations = {}
    for row in originals:
        name = f"pairs_{row['pairs']}_seed_{row['seed']}"
        evaluations[name] = evaluate_adapter(name, SOURCE / name / 'adapter', row)
    result = json.loads((OUT / CONTROL / 'result.json').read_text())
    evaluations[CONTROL] = evaluate_adapter(CONTROL, OUT / CONTROL / 'adapter', result)
    contrasts = [contrast(evaluations[CONTROL], evaluations['pairs_2000_seed_42'], 'primary_fixed_updates'),
                 contrast(evaluations['pairs_250_seed_42'], evaluations['pairs_2000_seed_42'], 'exploratory_original_endpoints'),
                 contrast(evaluations['pairs_250_seed_42'], evaluations[CONTROL], 'exploratory_extra_training')]
    original.save_json(OUT / 'statistics.json', {
        'method': 'paired percentile bootstrap of per-pair differences, 20000 resamples, rng=2026; exact McNemar via binomtest',
        'scope': 'conditional on fixed seed=42, fixed models and selected validation population; no training-seed uncertainty',
        'multiplicity': 'one primary contrast; other contrasts exploratory, unadjusted',
        'contrasts': contrasts})
    print(json.dumps(contrasts, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    if not args.evaluate_only:
        train_control()
    analyze()
