"""Sequential PRIMED training and evaluation with explicit local configuration."""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import torch
from torch.utils.data import DataLoader

from dataset.json_dataloader import JsonImageDataset, dataset_dict
from dataset.list_dataloader import ListDataset
from get_model import get_model, resolve_model_paths
from model.evaluate import evaluate_model
from model.evaluate_AUC import evaluate_model_AUC
from model.primed import fintune_model, reference_losses_enabled
from text_group import text_group
from util import (
    RAG_ori_list, create_collate_fn, generate_task_list, move_element,
    multi_collate_fn, seed_all, single_collate_fn,
)


DEFAULT_SEQUENCE = 'ranzcr&&chexchonet&&pd&&breakhis&&chaoyang&&nucls&&eyepacs&&airogs&&farfum-rop'
MULTILABEL_DATASETS = {'ranzcr', 'odir5k', 'aod+odir5k', 'NIH-Chest-X-ray-dataset'}


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes', 'on'):
        return True
    if value.lower() in ('false', '0', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError('Expected true/false, yes/no, on/off, or 1/0.')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--method', default='primed', choices=['primed'])
    parser.add_argument('--dataset_name', default=DEFAULT_SEQUENCE, help='Ordered task names separated by &&.')
    parser.add_argument('--json_dir', default=os.environ.get('PRIMED_JSON_DIR', ''))
    parser.add_argument('--RAG_dir', default=os.environ.get('PRIMED_RAG_DIR', ''), help='Directory of per-query CSV/JSON references.')
    parser.add_argument('--dataset_roots', default=os.environ.get('PRIMED_DATASET_ROOTS', ''), help='JSON object mapping task names to image roots (containing train/test subdirectories).')
    parser.add_argument('--model_name', default='biomed_clip', choices=['biomed_clip'])
    parser.add_argument('--model_config', default=None, help='Local OpenCLIP config JSON; alternatively PRIMED_MODEL_CONFIG.')
    parser.add_argument('--model_weights', default=None, help='Local checkpoint; alternatively PRIMED_MODEL_WEIGHTS.')
    parser.add_argument('--output_dir', default='./result', help='Parent directory for isolated per-run results.')
    parser.add_argument('--run_name', default='', help='Optional readable run prefix; a unique suffix is always added.')
    parser.add_argument('--image_error', choices=['raise', 'skip'], default='raise', help='Bad-image policy. skip warns and drops samples, never substitutes them.')
    parser.add_argument('--train_steps', type=int, default=1000)
    parser.add_argument('--warmup_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate for all tasks unless lr_list is specified.')
    parser.add_argument('--lr_list', nargs='+', type=float, default=None, help='One shared rate, or exactly one rate per task.')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--l2', type=float, default=0.5)
    parser.add_argument('--T', type=float, default=2.)
    parser.add_argument('--image_loss', type=float, default=1.)
    parser.add_argument('--text_loss', type=float, default=1.)
    parser.add_argument('--ablation_loss_2', type=float, default=0.)
    parser.add_argument('--ita', type=float, default=0.25)
    parser.add_argument('--ls', type=float, default=0.2)
    parser.add_argument('--feature_mse', type=float, default=0.)
    parser.add_argument('--weight_adjust', type=str_to_bool, nargs='?', const=True, default=False,
                        help='Use configured distillation weights; otherwise each enabled distillation term has weight 1.')
    parser.add_argument('--dfg', type=str_to_bool, nargs='?', const=True, default=True)
    parser.add_argument('--static_dfg', type=int, default=0, help='Average precision over the first N steps, then freeze; 0 updates every step.')
    parser.add_argument('--auc', type=str_to_bool, nargs='?', const=True, default=False)
    return parser


def validate_args(args):
    sequence = [name.strip() for name in args.dataset_name.split('&&') if name.strip()]
    if not sequence:
        raise ValueError('--dataset_name cannot be empty.')
    unknown = set(sequence) - text_group.keys()
    if unknown:
        raise ValueError(f'Missing class prompts for tasks: {sorted(unknown)}')
    if args.train_steps <= 0 or args.batch_size <= 0:
        raise ValueError('--train_steps and --batch_size must be positive.')
    if min(args.num_workers, args.warmup_length, args.static_dfg) < 0:
        raise ValueError('num_workers, warmup_length, and static_dfg must be nonnegative.')
    for name in ('l2', 'image_loss', 'text_loss', 'ablation_loss_2', 'ita', 'feature_mse'):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'--{name} must be finite and nonnegative.')
    if not math.isfinite(args.T) or args.T <= 0 or not 0 <= args.ls <= 1:
        raise ValueError('--T must be finite and positive; --ls must be in [0, 1].')
    rates = args.lr_list if args.lr_list is not None else [args.lr]
    if len(rates) == 1:
        rates = rates * len(sequence)
    if len(rates) != len(sequence):
        raise ValueError('--lr_list must contain one rate or exactly one rate per dataset.')
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError('Learning rates must be finite and positive.')
    args.lr_list = list(rates)
    if args.run_name and (not re.fullmatch(r'[A-Za-z0-9_.-]+', args.run_name) or args.run_name in ('.', '..')):
        raise ValueError('--run_name may contain only letters, digits, dots, underscores, and hyphens.')
    return sequence


def resolve_dataset_roots(config_path, sequence):
    roots = dict(dataset_dict)
    if config_path:
        config_path = Path(config_path).expanduser().resolve()
        with config_path.open(encoding='utf-8') as handle:
            configured = json.load(handle)
        if not isinstance(configured, dict):
            raise ValueError('--dataset_roots must contain a JSON object mapping task names to directories.')
        for name, value in configured.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Invalid image root for {name}.')
            path = Path(value).expanduser()
            roots[name] = str(path if path.is_absolute() else config_path.parent / path)
    result = {}
    for name in sequence:
        if not roots.get(name):
            raise ValueError(f'No image root configured for {name}; provide --dataset_roots.')
        path = Path(roots[name]).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f'Image root for {name} does not exist: {path}')
        result[name] = str(path)
    return result


def create_run_directory(args, sequence):
    parent = Path(args.output_dir) / args.method / args.model_name
    parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256('&&'.join(sequence).encode()).hexdigest()[:10]
    name = args.run_name or f'tasks-{digest}'
    # Atomic directory reservation also prevents collisions for concurrent/repeated runs.
    return Path(tempfile.mkdtemp(prefix=f'{name}-seed{args.seed}-', dir=parent))


def save_results(out_path, sequence, results, auc_results=None):
    header = ['Trained_On'] + [f'Eval_On_{name}' for name in sequence]
    matrices = [('result.csv', results)]
    if auc_results is not None:
        matrices.append(('auc.csv', auc_results))
    for filename, matrix in matrices:
        destination = Path(out_path) / filename
        temporary = destination.with_suffix('.csv.tmp')
        with temporary.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for name, row in zip(sequence, matrix):
                writer.writerow([name] + row)
        os.replace(temporary, destination)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    sequence = validate_args(args)
    roots = resolve_dataset_roots(args.dataset_roots, sequence)
    if not args.json_dir or not Path(args.json_dir).expanduser().is_dir():
        raise ValueError('Provide an existing --json_dir containing task annotation files.')
    args.json_dir = str(Path(args.json_dir).expanduser().resolve())
    for name in sequence:
        annotation = Path(args.json_dir) / f'{name}_annotation.json'
        if not annotation.is_file():
            raise FileNotFoundError(f'Missing annotation: {annotation}')
    use_reference = reference_losses_enabled(args)
    if use_reference:
        if not args.RAG_dir or not Path(args.RAG_dir).expanduser().is_dir():
            raise ValueError('Reference losses are enabled; provide an existing --RAG_dir.')
        args.RAG_dir = str(Path(args.RAG_dir).expanduser().resolve())
    args.model_config, args.model_weights = resolve_model_paths(args.model_config, args.model_weights)
    seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_path = create_run_directory(args, sequence)
    with (out_path / 'run_config.json').open('w', encoding='utf-8') as handle:
        json.dump({**vars(args), 'dataset_sequence': sequence, 'resolved_dataset_roots': roots}, handle, indent=2)
    print(f'Using device: {device}; results: {out_path}')
    model, tokenizer, preprocess = get_model(
        args.model_name, config_path=args.model_config, weight_path=args.model_weights, device=device,
    )
    results = [[None for _ in sequence] for _ in sequence]
    auc_results = [[None for _ in sequence] for _ in sequence] if args.auc else None
    list_a, list_b, list_c = list(RAG_ori_list), [], []

    for i, train_name in enumerate(sequence):
        args.lr = args.lr_list[i]
        print(f'Stage {i + 1}/{len(sequence)}: {train_name}, lr={args.lr}')
        ref_loader = None
        if use_reference:
            other = generate_task_list(args.RAG_dir, list_a, 'random_m', 10, m=1000)
            previous_fields = generate_task_list(args.RAG_dir, list_b, 'all_for_category', 30)
            previous_tasks = generate_task_list(args.RAG_dir, list_c, 'all_for_category', 80)
            references = (other or []) + (previous_fields or []) + (previous_tasks or [])
            if not references:
                raise ValueError('Reference losses are enabled but no reference samples were selected.')
            ref_loader = DataLoader(
                ListDataset(references, transform=preprocess, on_error=args.image_error),
                batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                pin_memory=device.type == 'cuda', collate_fn=create_collate_fn(tokenizer),
            )
        multi = train_name in MULTILABEL_DATASETS
        texts = tokenizer(text_group[train_name]).to(device)
        train_data = JsonImageDataset(
            Path(args.json_dir) / f'{train_name}_annotation.json', split='train',
            dataset_name=train_name, transform=preprocess, root=roots[train_name], on_error=args.image_error,
        )
        if not len(train_data):
            raise ValueError(f'Empty training split for {train_name}.')
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            pin_memory=device.type == 'cuda', collate_fn=multi_collate_fn if multi else single_collate_fn,
        )
        teacher = copy.deepcopy(model).eval().requires_grad_(False) if use_reference else None
        model = fintune_model(model, teacher, train_loader, ref_loader, texts, device, args,
                              label_type='multi' if multi else 'single')
        del teacher
        move_element(train_name, list_a, list_b)
        list_c.append(train_name)

        for j, test_name in enumerate(sequence):
            multi = test_name in MULTILABEL_DATASETS
            eval_texts = tokenizer(text_group[test_name]).to(device)
            test_data = JsonImageDataset(
                Path(args.json_dir) / f'{test_name}_annotation.json', split='test',
                dataset_name=test_name, transform=preprocess, root=roots[test_name], on_error=args.image_error,
            )
            test_loader = DataLoader(
                test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                pin_memory=device.type == 'cuda', collate_fn=multi_collate_fn if multi else single_collate_fn,
            )
            kwargs = dict(label_type='multi' if multi else 'single', description=f'Evaluating {test_name}')
            if args.auc:
                accuracy, _, _, auc, reason = evaluate_model_AUC(model, test_loader, device, eval_texts, **kwargs)
                if auc is None or not math.isfinite(auc):
                    print(f'Warning: no valid AUC for {test_name}: {reason}')
                    auc_results[i][j] = None
                else:
                    auc_results[i][j] = f'{auc:.6f}'
            else:
                accuracy, _, _ = evaluate_model(model, test_loader, device, eval_texts, **kwargs)
            results[i][j] = f'{accuracy:.2f}'
            print(f'{test_name}: accuracy={accuracy:.2f}%')
        # Preserve completed stages if a later task fails; each run has its own directory.
        save_results(out_path, sequence, results, auc_results)
    print(f'Training complete. Results saved to {out_path}')
    return out_path


if __name__ == '__main__':
    main()
