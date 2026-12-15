import torch.nn.functional as F
import torch.nn as nn

def l2_loss(model, model_ref):
    """
    計算當前模型與參考模型參數之間的 L2 損失 (均方誤差和)。
    """
    loss = 0.0
    for param_q, param_k in zip(model.parameters(), model_ref.parameters()):
        loss += F.mse_loss(param_q, param_k.detach(), reduction="sum")
    return loss

def ewc_loss(model, model_ref, precision_matrices):
    loss = 0.0
    for (name_q, param_q), (_, param_k) in zip(model.named_parameters(), model_ref.named_parameters()):
        _loss = precision_matrices[name_q] * (param_q - param_k.detach()) ** 2
        loss += _loss.sum()
    return loss

def distillation(t, s, T=2, reduction="mean"):
    if T <= 0:
        raise ValueError("Distillation temperature T must be positive.")
    p = F.softmax(t.detach() / T, dim=1)
    loss = F.cross_entropy(s / T, p, reduction=reduction) * (T ** 2)
    return loss

def snd_image_distillation(student_logits, teacher_logits, feature_criterion=None, T=2):
    if feature_criterion:
        return feature_criterion(student_logits, teacher_logits)

    soft_labels = nn.functional.softmax(teacher_logits.detach() / T, dim=-1)
    return nn.functional.cross_entropy(student_logits / T, soft_labels, reduction="mean") * (T**2)
