"""PRIMED fine-tuning with detached teacher targets and safe DFG updates."""

import copy

import torch
import torch.nn.functional as F
from tqdm import tqdm

from loss import distillation, ewc_loss, l2_loss
from util import cosine_lr


REFERENCE_WEIGHTS = ('image_loss', 'text_loss', 'ablation_loss_2', 'ita', 'feature_mse')


def reference_losses_enabled(args):
    return any(getattr(args, name, 0.0) > 0 for name in REFERENCE_WEIGHTS)


def repeat_batches(loader, name='training'):
    """Re-enter the loader each epoch, without caching tensors or replaying transforms."""
    if loader is None:
        raise ValueError(f'{name} loader is required.')
    while True:
        yielded = False
        for images, labels in loader:
            if images is None or images.numel() == 0:
                continue
            yielded = True
            yield images, labels
        if not yielded:
            raise ValueError(f'{name} loader contains no valid image batches.')


def create_multi_hot_labels(labels, num_classes):
    multi_hot = torch.zeros(len(labels), num_classes, dtype=torch.float32)
    for i, label_list in enumerate(labels):
        indices = torch.as_tensor(label_list, dtype=torch.long, device='cpu').reshape(-1)
        if indices.numel():
            if (indices < 0).any() or (indices >= num_classes).any():
                raise ValueError(f'Label indices must be in [0, {num_classes}).')
            multi_hot[i, indices] = 1.0
    return multi_hot


def reference_loss(model, teacher, images, texts, args):
    """Return the reference objective; teacher features AND temperature are fixed."""
    image_features = F.normalize(model.encode_image(images), dim=-1)
    text_features = F.normalize(model.encode_text(texts), dim=-1)
    student_scale = model.logit_scale.exp()
    logits = student_scale * image_features @ text_features.t()
    loss = logits.new_zeros(())
    values = {}

    needs_teacher = any(getattr(args, name, 0.0) > 0 for name in
                        ('image_loss', 'text_loss', 'ablation_loss_2', 'feature_mse'))
    if needs_teacher:
        if teacher is None:
            raise ValueError('A teacher model is required for distillation / feature MSE.')
        with torch.no_grad():
            teacher_images = F.normalize(teacher.encode_image(images), dim=-1)
            teacher_texts = F.normalize(teacher.encode_text(texts), dim=-1)
            teacher_scale = teacher.logit_scale.exp()
            teacher_logits = teacher_scale * teacher_images @ teacher_texts.t()

    if args.feature_mse > 0:
        term = args.feature_mse * F.mse_loss(image_features, teacher_images)
        loss = loss + term
        values['feature_mse'] = term.item()

    for weight_name, transpose in (('image_loss', False), ('text_loss', True)):
        configured_weight = getattr(args, weight_name)
        if configured_weight > 0:
            target = teacher_logits.t() if transpose else teacher_logits
            prediction = logits.t() if transpose else logits
            weight = configured_weight if args.weight_adjust else 1.0
            term = weight * distillation(target, prediction, T=args.T)
            loss = loss + term
            values[weight_name] = term.item()

    if args.ablation_loss_2 > 0 and images.shape[0] > 1:
        mask = torch.eye(images.shape[0], device=images.device, dtype=torch.bool)
        target = (teacher_scale * teacher_images @ teacher_images.t()).masked_fill(mask, -1e9)
        prediction = (student_scale * image_features @ image_features.t()).masked_fill(mask, -1e9)
        weight = args.ablation_loss_2 if args.weight_adjust else 1.0
        term = weight * distillation(target, prediction, T=args.T)
        loss = loss + term
        values['img_img_distill'] = term.item()

    if args.ita > 0:
        targets = torch.arange(images.shape[0], device=images.device)
        term = args.ita * (
            F.cross_entropy(logits, targets, label_smoothing=args.ls)
            + F.cross_entropy(logits.t(), targets, label_smoothing=args.ls)
        )
        loss = loss + term
        values['ita'] = term.item()
    return loss, values


def precision_from_loss(model, loss):
    """Compute detached, per-tensor mean-normalized squared reference gradients.

    autograd.grad does not populate parameter .grad. Retain the graph for the
    single, combined backward call used for the actual optimizer update.
    Zero reference gradients produce zero precision, not 0/0.
    """
    named_params = dict(model.named_parameters())
    active = {name: param for name, param in named_params.items() if param.requires_grad}
    gradients = {}
    if loss.requires_grad and active:
        grads = torch.autograd.grad(loss, tuple(active.values()), retain_graph=True, allow_unused=True)
        gradients = dict(zip(active, grads))
    precision = {}
    for name, param in named_params.items():
        grad = gradients.get(name)
        if grad is None or 'logit_scale' in name:
            precision[name] = torch.full_like(param, 1e-6)
        else:
            # Accumulate in at least float32, including when model weights are fp16.
            dtype = torch.float64 if grad.dtype == torch.float64 else torch.float32
            squared = grad.detach().to(dtype=dtype).square()
            if not torch.isfinite(squared).all():
                raise FloatingPointError(f'Non-finite DFG gradient for {name}.')
            precision[name] = squared / squared.mean().clamp_min(1e-12)
    return precision


def fintune_model(model, teacher0, train_loader, trainref_loader, texts, device, args, label_type='single'):
    """Fine-tune for train_steps optimizer updates (static_dfg freezes only precision)."""
    if args.method != 'primed':
        raise ValueError('This implementation supports only method=primed.')
    if args.train_steps <= 0 or args.static_dfg < 0 or args.l2 < 0:
        raise ValueError('train_steps must be positive; static_dfg and l2 must be nonnegative.')
    if label_type not in ('single', 'multi'):
        raise ValueError(f'Unsupported label_type: {label_type}')

    use_reference = reference_losses_enabled(args)
    if use_reference and trainref_loader is None:
        raise ValueError('A reference loader is required when reference losses are enabled.')
    if teacher0 is model:
        raise ValueError('Teacher and student must be separate models.')
    if teacher0 is not None:
        teacher0.to(device).eval().requires_grad_(False)
    anchor = copy.deepcopy(model).to(device).eval().requires_grad_(False) if args.l2 > 0 else None
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr,
        betas=(0.9, 0.999), eps=1e-6, weight_decay=0.,
    )
    lr_adjuster = cosine_lr(optimizer, args.lr, args.warmup_length, args.train_steps)
    loss_fn = torch.nn.BCEWithLogitsLoss() if label_type == 'multi' else torch.nn.CrossEntropyLoss()
    train_iterator = repeat_batches(train_loader, 'training')
    ref_iterator = repeat_batches(trainref_loader, 'reference') if use_reference else None
    precision = None
    precision_updates = 0
    use_dfg = args.dfg and args.l2 > 0 and use_reference
    model.train()
    progress = tqdm(range(args.train_steps), desc=f'PRIMED ({args.train_steps} steps)')

    for step in progress:
        images, labels = next(train_iterator)
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # Apply warmup to the FIRST optimizer update, not the next one.
        lr_adjuster(step)
        image_features = F.normalize(model.encode_image(images), dim=-1)
        text_features = F.normalize(model.encode_text(texts), dim=-1)
        logits = model.logit_scale.exp() * image_features @ text_features.t()
        if label_type == 'multi':
            targets = create_multi_hot_labels(labels, len(texts)).to(device)
        else:
            targets = labels.to(device, non_blocking=True)
        ce_loss = loss_fn(logits, targets)
        ref_loss = ce_loss.new_zeros(())
        values = {}
        if use_reference:
            ref_images, ref_texts = next(ref_iterator)
            ref_loss, values = reference_loss(
                model, teacher0, ref_images.to(device, non_blocking=True),
                ref_texts.to(device, non_blocking=True), args,
            )

        if use_dfg and (args.static_dfg == 0 or step < args.static_dfg):
            current_precision = precision_from_loss(model, ref_loss)
            if args.static_dfg > 0 and precision is not None:
                for name in current_precision:
                    precision[name] = (precision[name] * precision_updates + current_precision[name]) / (precision_updates + 1)
            else:
                precision = current_precision
            precision_updates += 1

        wc_loss = ce_loss.new_zeros(())
        if args.l2 > 0:
            # With every reference loss disabled, there is no Fisher estimate:
            # use ordinary L2 rather than undefined / arbitrary precision.
            penalty = ewc_loss(model, anchor, precision) if use_dfg else l2_loss(model, anchor)
            wc_loss = args.l2 * penalty
        total_loss = ce_loss + ref_loss + wc_loss
        if not torch.isfinite(total_loss):
            raise FloatingPointError(f'Non-finite training loss at step {step}.')
        total_loss.backward()
        optimizer.step()
        progress.set_postfix(
            ce_loss=f'{ce_loss.item():.4f}', wc_loss=f'{wc_loss.item():.4f}',
            lr=f'{optimizer.param_groups[0]["lr"]:.2e}', **values,
        )
    return model
