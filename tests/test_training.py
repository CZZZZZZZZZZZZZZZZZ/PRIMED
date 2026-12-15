import copy

import pytest
import torch
import torch.nn.functional as F

from loss import distillation
from model import primed


def disable_reference(args):
    for name in primed.REFERENCE_WEIGHTS:
        setattr(args, name, 0.)


@pytest.mark.parametrize('dfg', [True, False])
@pytest.mark.parametrize('l2', [0., .5])
@pytest.mark.parametrize('reference', [True, False])
@pytest.mark.parametrize('static_steps', [0, 1, 2])
def test_training_switches_on_cpu(model, args, batches, ref_batches, texts, dfg, l2, reference, static_steps):
    args.dfg, args.l2, args.static_dfg = dfg, l2, static_steps
    teacher = copy.deepcopy(model)
    before = [p.detach().clone() for p in model.parameters()]
    if not reference:
        disable_reference(args)
        ref_batches, teacher = None, None
    result = primed.fintune_model(model, teacher, batches, ref_batches, texts, 'cpu', args)
    assert result is model
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))
    if teacher is not None:
        assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())


def test_static_precision_does_not_disable_reference_gradients(model, args, batches, ref_batches, texts, monkeypatch):
    args.static_dfg = 1
    seen_reference_steps, zeros, rates = [], [], []
    real_reference = primed.reference_loss
    real_zero = torch.optim.Adam.zero_grad
    real_step = torch.optim.Adam.step
    calls = 0

    def traced_reference(*values):
        nonlocal calls
        step = calls
        calls += 1
        loss, info = real_reference(*values)
        loss.register_hook(lambda grad: seen_reference_steps.append(step))
        return loss, info

    def traced_zero(self, *values, **kw):
        zeros.append(True)
        return real_zero(self, *values, **kw)

    def traced_step(self, *values, **kw):
        rates.append(self.param_groups[0]['lr'])
        return real_step(self, *values, **kw)

    monkeypatch.setattr(primed, 'reference_loss', traced_reference)
    monkeypatch.setattr(torch.optim.Adam, 'zero_grad', traced_zero)
    monkeypatch.setattr(torch.optim.Adam, 'step', traced_step)
    primed.fintune_model(model, copy.deepcopy(model), batches, ref_batches, texts, 'cpu', args)
    assert len(zeros) == args.train_steps
    assert set(seen_reference_steps) == {0, 1, 2}
    assert rates == pytest.approx([1e-7, 2e-7, 3e-7])


@pytest.mark.parametrize('only_image_distillation', [False, True])
def test_single_reference_item_has_finite_parameters(model, args, batches, texts, only_image_distillation):
    if only_image_distillation:
        disable_reference(args)
        args.ablation_loss_2 = 1.
    ref = [(torch.randn(1, 4, dtype=torch.float64), torch.randn(1, 4, dtype=torch.float64))]
    primed.fintune_model(model, copy.deepcopy(model), batches, ref, texts, 'cpu', args)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_zero_reference_gradients_do_not_make_nan(model):
    inputs = torch.randn(2, 4, dtype=torch.float64)
    loss = (model.encode_image(inputs) * 0).sum()
    precision = primed.precision_from_loss(model, loss)
    assert all(torch.isfinite(weight).all() for weight in precision.values())
    assert torch.count_nonzero(precision['image_proj.weight']) == 0
    assert all(p.grad is None for p in model.parameters())


def test_distillation_target_is_detached():
    target = torch.randn(3, 3, requires_grad=True)
    student = torch.randn(3, 3, requires_grad=True)
    distillation(target, student).backward()
    assert target.grad is None
    assert student.grad is not None
    with pytest.raises(ValueError, match='temperature'):
        distillation(target, student, T=0)


def test_reference_uses_teacher_temperature(model, args, ref_batches):
    teacher = copy.deepcopy(model)
    teacher.logit_scale.data.fill_(.2)
    model.logit_scale.data.fill_(1.3)
    disable_reference(args)
    args.image_loss = 1.
    images, texts = ref_batches[0]
    loss, _ = primed.reference_loss(model, teacher, images, texts, args)
    with torch.no_grad():
        teacher_logits = teacher.logit_scale.exp() * F.normalize(teacher.encode_image(images), dim=-1) @ F.normalize(teacher.encode_text(texts), dim=-1).t()
    student_logits = model.logit_scale.exp() * F.normalize(model.encode_image(images), dim=-1) @ F.normalize(model.encode_text(texts), dim=-1).t()
    expected = F.cross_entropy(student_logits / args.T, F.softmax(teacher_logits / args.T, dim=1)) * args.T ** 2
    assert torch.allclose(loss, expected)
    expected_grad = torch.autograd.grad(expected, model.logit_scale)[0]
    loss.backward()
    assert torch.allclose(model.logit_scale.grad, expected_grad)
    assert all(p.grad is None for p in teacher.parameters())


def test_feature_mse_weight_is_applied(model, args, ref_batches):
    teacher = copy.deepcopy(model)
    teacher.image_proj.weight.data.add_(.2)
    disable_reference(args)
    args.feature_mse = .2
    small, _ = primed.reference_loss(model, teacher, *ref_batches[0], args)
    args.feature_mse = .8
    large, _ = primed.reference_loss(model, teacher, *ref_batches[0], args)
    assert small > 0
    assert torch.allclose(large, 4 * small)


def test_batches_are_reloaded_instead_of_cached():
    class Loader:
        epochs = 0

        def __iter__(self):
            self.epochs += 1
            yield torch.tensor([self.epochs]), torch.tensor([0])

    loader = Loader()
    iterator = primed.repeat_batches(loader)
    values = [next(iterator)[0].item() for _ in range(3)]
    assert values == [1, 2, 3]
    assert loader.epochs == 3


@pytest.mark.parametrize('loader', [[], [(torch.tensor([]), torch.tensor([]))], None])
def test_empty_loader_fails_instead_of_looping(loader):
    with pytest.raises(ValueError, match='loader'):
        next(primed.repeat_batches(loader))


def test_multi_label_training(model, args, ref_batches, texts):
    batches = [(torch.randn(3, 4, dtype=torch.float64), [torch.tensor([0, 2]), torch.tensor([], dtype=torch.long), torch.tensor([1])])]
    primed.fintune_model(model, copy.deepcopy(model), batches, ref_batches, texts, 'cpu', args, label_type='multi')
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_multihot_accepts_lists_and_validates_indices():
    assert primed.create_multi_hot_labels([[0, 2], []], 3).tolist() == [[1., 0., 1.], [0., 0., 0.]]
    with pytest.raises(ValueError, match='Label indices'):
        primed.create_multi_hot_labels([[-1]], 3)
