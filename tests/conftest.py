import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from model import primed


class TinyCLIP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.image_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
        self.text_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.float64)
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(2.), dtype=torch.float64))

    def encode_image(self, inputs):
        return self.image_proj(inputs)

    def encode_text(self, inputs):
        return self.text_proj(inputs)


class QuietProgress:
    def __init__(self, iterable, **kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix(self, **kwargs):
        pass


@pytest.fixture(autouse=True)
def quiet_cpu(monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    monkeypatch.setattr(primed, 'tqdm', QuietProgress)


@pytest.fixture
def model():
    return TinyCLIP()


@pytest.fixture
def args():
    return main.build_parser().parse_args(['--train_steps', '3', '--num_workers', '0'])


@pytest.fixture
def batches():
    return [(torch.randn(4, 4, dtype=torch.float64), torch.tensor([0, 1, 2, 1]))]


@pytest.fixture
def ref_batches():
    return [(torch.randn(4, 4, dtype=torch.float64), torch.randn(4, 4, dtype=torch.float64))]


@pytest.fixture
def texts():
    return torch.randn(3, 4, dtype=torch.float64)
