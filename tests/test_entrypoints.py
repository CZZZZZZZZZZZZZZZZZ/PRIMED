import csv
import json
from pathlib import Path

from PIL import Image
import pytest
import torch

import main
import RAG_find
from util import RAG_ori_list


@pytest.mark.parametrize('stages', ['A', 'AB', 'ABC'])
def test_rag_entry_accepts_three_model_outputs(tmp_path, monkeypatch, model, stages):
    queries = tmp_path / 'queries.json'
    queries.write_text(json.dumps([{'X-ray': 'test query'}]))
    embeddings = tmp_path / 'embeddings.pt'
    embeddings.touch()
    loaded, searches = [], []

    def get_model(*args, **kwargs):
        loaded.append(True)
        return model, 'tokenizer', 'preprocess'

    monkeypatch.setattr(RAG_find, 'get_model', get_model)
    monkeypatch.setattr(RAG_find, 'load_data_from_pt_file', lambda path: (torch.ones(1, 4), ['image.png'], ['caption']))
    monkeypatch.setattr(RAG_find, 'search_and_save', lambda **kwargs: searches.append(kwargs))
    args = RAG_find.build_parser().parse_args([
        '--json-file', str(queries), '--pt-file', str(embeddings), '--output-dir', str(tmp_path / 'out'),
        '--api-url', 'http://localhost:8000/embeddings', '--embedding-model', 'local-model', '--stages', stages,
    ])
    RAG_find.main(args)
    assert bool(loaded) == ('B' in stages)
    assert len(searches) == 1
    assert searches[0]['api_url'] == args.api_url
    assert searches[0]['embedding_model'] == 'local-model'
    if 'B' in stages:
        assert searches[0]['clip_preprocess'] == 'preprocess'


def test_rag_requires_embedding_configuration():
    args = RAG_find.build_parser().parse_args(['--api-url', '', '--embedding-model', ''])
    with pytest.raises(ValueError, match='api-url'):
        RAG_find.main(args)


@pytest.fixture
def local_experiment(tmp_path, monkeypatch, model):
    annotations = tmp_path / 'annotations'
    annotations.mkdir()
    roots = {}
    for name in ('breakhis', 'chaoyang'):
        root = tmp_path / name
        roots[name] = str(root)
        for split in ('train', 'test'):
            (root / split).mkdir(parents=True)
            for index, color in enumerate(((255, 20, 40), (30, 250, 70))):
                Image.new('RGB', (2, 2), color).save(root / split / f'{index}.png')
        (annotations / f'{name}_annotation.json').write_text(json.dumps({
            'data': {split: [['0.png', 0], ['1.png', 1]] for split in ('train', 'test')}
        }))
    root_config = tmp_path / 'roots.json'
    root_config.write_text(json.dumps(roots))
    model_config = tmp_path / 'model.json'
    model_config.write_text('{}')
    weights = tmp_path / 'weights.pt'
    weights.touch()
    rag = tmp_path / 'rag'
    rag.mkdir()

    def tokenize(prompts):
        return torch.tensor([[1., i + .2, (i % 2) + .1, .7] for i, _ in enumerate(prompts)], dtype=torch.float64)

    def transform(image):
        channels = image.convert('RGB').getpixel((0, 0))
        return torch.tensor([*(channel / 255. for channel in channels), 1.], dtype=torch.float64)

    monkeypatch.setattr(main, 'get_model', lambda *a, **kw: (model, tokenize, transform))
    references = [{'image_path': str(Path(roots['breakhis']) / 'train' / f'{i}.png'),
                   'query_caption': 'query', 'original_caption': f'caption {i}'} for i in range(2)]
    monkeypatch.setattr(main, 'generate_task_list', lambda root, categories, *a, **kw: references if categories else [])
    return [
        '--dataset_name', 'breakhis&&chaoyang', '--json_dir', str(annotations),
        '--dataset_roots', str(root_config), '--RAG_dir', str(rag),
        '--model_config', str(model_config), '--model_weights', str(weights),
        '--output_dir', str(tmp_path / 'results'), '--train_steps', '2', '--warmup_length', '2',
        '--batch_size', '2', '--num_workers', '0', '--auc', 'True', '--static_dfg', '1',
    ]


def test_two_task_training_evaluation_and_isolated_outputs(local_experiment):
    original_domains = list(RAG_ori_list)
    first = main.main(local_experiment)
    second = main.main(local_experiment)
    assert first != second
    assert RAG_ori_list == original_domains
    for run in (first, second):
        metadata = json.loads((run / 'run_config.json').read_text())
        assert metadata['dataset_sequence'] == ['breakhis', 'chaoyang']
        for filename in ('result.csv', 'auc.csv'):
            with (run / filename).open() as handle:
                rows = list(csv.reader(handle))
            assert len(rows) == 3
            assert [row[0] for row in rows[1:]] == ['breakhis', 'chaoyang']
            assert all(cell != '' for row in rows[1:] for cell in row[1:])


def test_training_with_all_reference_losses_disabled_needs_no_rag(local_experiment, monkeypatch):
    def no_retrieval(*args, **kwargs):
        pytest.fail('Retrieval must not run when every reference loss is disabled.')

    monkeypatch.setattr(main, 'generate_task_list', no_retrieval)
    output = main.main(local_experiment + [
        '--RAG_dir', '', '--image_loss', '0', '--text_loss', '0', '--ita', '0', '--l2', '0',
    ])
    assert (output / 'result.csv').is_file()


def test_completed_stage_survives_later_failure(local_experiment, monkeypatch):
    real_train = main.fintune_model
    count = 0

    def fail_second(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError('simulated second-task failure')
        return real_train(*args, **kwargs)

    monkeypatch.setattr(main, 'fintune_model', fail_second)
    with pytest.raises(RuntimeError, match='simulated'):
        main.main(local_experiment)
    output_base = Path(local_experiment[local_experiment.index('--output_dir') + 1])
    files = list(output_base.rglob('result.csv'))
    assert len(files) == 1
    with files[0].open() as handle:
        rows = list(csv.reader(handle))
    assert all(rows[1][1:])
    assert rows[2][1:] == ['', '']
