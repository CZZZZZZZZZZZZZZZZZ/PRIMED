import csv
import json
from pathlib import Path
import sys
import types

from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

from dataset.json_dataloader import JsonImageDataset
from dataset.list_dataloader import ListDataset
import get_model
import main
from model.primed import repeat_batches
from util import create_collate_fn, multi_collate_fn, single_collate_fn


@pytest.fixture
def image_data(tmp_path):
    (tmp_path / 'test').mkdir()
    good = tmp_path / 'test' / 'good.png'
    Image.new('RGB', (2, 2)).save(good)
    annotation = tmp_path / 'task.json'
    annotation.write_text(json.dumps({'data': {'test': [['missing.png', 0], ['good.png', 1]]}}))
    return annotation, good


def test_bad_json_image_raises_by_default(tmp_path, image_data):
    annotation, _ = image_data
    dataset = JsonImageDataset(annotation, split='test', root=tmp_path, transform=ToTensor())
    with pytest.raises(OSError, match='missing.png'):
        dataset[0]


def test_skip_bad_image_does_not_substitute_next_sample(tmp_path, image_data):
    annotation, _ = image_data
    dataset = JsonImageDataset(annotation, split='test', root=tmp_path, transform=ToTensor(), on_error='skip')
    loader = DataLoader(dataset, batch_size=2, collate_fn=single_collate_fn)
    with pytest.warns(RuntimeWarning, match='missing.png'):
        images, labels = next(iter(loader))
    assert images.shape[0] == 1
    assert labels.tolist() == [1]


def test_all_bad_images_terminate_without_recursion(tmp_path, image_data):
    annotation, _ = image_data
    dataset = JsonImageDataset(annotation, split='test', root=tmp_path, transform=ToTensor(), on_error='skip')
    dataset.samples = [['missing.png', 0]]
    loader = DataLoader(dataset, collate_fn=single_collate_fn)
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match='no valid'):
        next(repeat_batches(loader))


def test_reference_images_raise_or_skip(image_data):
    _, good = image_data
    metadata = [{'image_path': str(good.parent / 'bad.png')}, {'image_path': str(good), 'query_caption': 'query', 'original_caption': 'caption'}]
    dataset = ListDataset(metadata, transform=ToTensor())
    with pytest.raises(OSError, match='bad.png'):
        dataset[0]
    dataset = ListDataset(metadata, transform=ToTensor(), on_error='skip')
    collate = create_collate_fn(lambda texts: torch.arange(len(texts)).reshape(-1, 1))
    with pytest.warns(RuntimeWarning):
        images, texts = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate)))
    assert images.shape[0] == texts.shape[0] == 1
    assert dataset[1][1] == 'query:caption'


def test_collate_filters_invalid_items_for_all_label_types():
    bad = (None, None)
    images, labels = multi_collate_fn([bad, (torch.ones(3, 2, 2), torch.tensor([0, 1]))])
    assert images.shape[0] == len(labels) == 1
    assert single_collate_fn([bad])[0].numel() == 0
    assert multi_collate_fn([bad])[0].numel() == 0
    assert create_collate_fn(lambda texts: texts)([bad])[0].numel() == 0


@pytest.mark.parametrize('flag', ['--dfg', '--auc', '--weight_adjust'])
@pytest.mark.parametrize('value,expected', [('False', False), ('0', False), ('no', False), ('True', True), ('1', True)])
def test_boolean_arguments(flag, value, expected):
    args = main.build_parser().parse_args([flag, value])
    assert getattr(args, flag[2:]) is expected


def test_bare_boolean_flag_and_invalid_value():
    assert main.build_parser().parse_args(['--auc']).auc
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(['--dfg', 'maybe'])


def test_learning_rate_configuration_scales_to_15_tasks():
    tasks = main.DEFAULT_SEQUENCE + '&&aod&&bmc&&isic2024&&nctcrche100k&&NIH-Chest-X-ray-dataset&&PITVIS'
    args = main.build_parser().parse_args(['--dataset_name', tasks, '--lr', '0.00002'])
    assert len(main.validate_args(args)) == 15
    assert args.lr_list == [2e-5] * 15
    args.lr_list = [1e-5, 2e-5]
    with pytest.raises(ValueError, match='lr_list'):
        main.validate_args(args)


@pytest.mark.parametrize('flag,value', [('--train_steps', '0'), ('--static_dfg', '-1'), ('--l2', '-1'), ('--T', '0'), ('--ls', '2'), ('--image_loss', 'nan'), ('--lr', '0')])
def test_invalid_training_arguments_are_rejected(flag, value):
    args = main.build_parser().parse_args([flag, value])
    with pytest.raises(ValueError):
        main.validate_args(args)


def test_relative_dataset_roots(tmp_path):
    (tmp_path / 'images').mkdir()
    config = tmp_path / 'roots.json'
    config.write_text(json.dumps({'ranzcr': 'images'}))
    assert main.resolve_dataset_roots(config, ['ranzcr']) == {'ranzcr': str(tmp_path / 'images')}
    with pytest.raises(ValueError, match='No image root'):
        main.resolve_dataset_roots('', ['ranzcr'])


def test_runs_cannot_overwrite_each_other(tmp_path, args):
    args.output_dir = str(tmp_path)
    sequence = main.validate_args(args)
    first = main.create_run_directory(args, sequence)
    second = main.create_run_directory(args, sequence)
    third = main.create_run_directory(args, list(reversed(sequence)))
    assert len({first, second, third}) == 3
    assert first.parent == second.parent == third.parent
    matrix = [[None] * len(sequence) for _ in sequence]
    matrix[0][0] = '80.00'
    main.save_results(first, sequence, matrix, [[None] * len(sequence) for _ in sequence])
    with (first / 'auc.csv').open() as handle:
        assert list(csv.reader(handle))[1][1] == ''  # unavailable is NOT zero AUC
    assert not list(first.glob('*.tmp'))
    assert not (second / 'result.csv').exists()


def test_model_paths_fail_clearly(monkeypatch, tmp_path):
    monkeypatch.delenv('PRIMED_MODEL_CONFIG', raising=False)
    monkeypatch.delenv('PRIMED_MODEL_WEIGHTS', raising=False)
    with pytest.raises(ValueError, match='model_config'):
        get_model.resolve_model_paths()
    with pytest.raises(FileNotFoundError):
        get_model.resolve_model_paths(tmp_path / 'missing', tmp_path / 'weights')


def test_model_loader_returns_three_items_without_network(tmp_path, monkeypatch, model):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'model_cfg': {'embed_dim': 4}, 'preprocess_cfg': {'size': 224}}))
    weights = tmp_path / 'weights.pt'
    weights.touch()
    factory = types.ModuleType('open_clip.factory')
    factory._MODEL_CONFIGS = {}
    fake_clip = types.ModuleType('open_clip')
    fake_clip.get_tokenizer = lambda name: 'tokenizer'
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return model, 'training-transform', 'evaluation-transform'

    fake_clip.create_model_and_transforms = create
    monkeypatch.setitem(sys.modules, 'open_clip', fake_clip)
    monkeypatch.setitem(sys.modules, 'open_clip.factory', factory)
    monkeypatch.setenv('PRIMED_MODEL_CONFIG', str(config))
    monkeypatch.setenv('PRIMED_MODEL_WEIGHTS', str(weights))
    result = get_model.get_model('biomed_clip', device='cpu')
    assert result == (model, 'tokenizer', 'evaluation-transform')
    assert calls[0]['pretrained'] == str(weights)
    assert not model.training


@pytest.mark.parametrize('auc', [False, True])
def test_empty_evaluation_fails_clearly(model, texts, auc):
    from model.evaluate import evaluate_model
    from model.evaluate_AUC import evaluate_model_AUC
    evaluator = evaluate_model_AUC if auc else evaluate_model
    with pytest.raises(ValueError, match='no valid images'):
        evaluator(model, [(torch.tensor([]), torch.tensor([]))], 'cpu', texts)
