import os
import json
import argparse
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import itertools
import csv
import copy

# 假设这些是您本地的辅助模块
from get_model import get_model
from dataset.json_dataloader import JsonImageDataset
from util import single_collate_fn, multi_collate_fn, cosine_lr
from text_group import text_group

# 导入 PyTorch 的 LambdaLR 调度器
from torch.optim.lr_scheduler import LambdaLR
from loss import l2_loss


import numpy as np

# 新增：AUC 计算
try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None
    print("[WARN] sklearn 未安装，AUC 将返回 None。请先安装: pip install scikit-learn")


# CHANGED: 修改返回值为 (auc, reason)
def _safe_multilabel_macro_auc(y_true_np, y_score_np):
    """
    对多标签任务逐列计算ROC-AUC，忽略没有正/负样本的列，最后宏平均。
    y_true_np: (N, C) 0/1
    y_score_np: (N, C) 任意连续分数(这里使用sigmoid后概率)
    返回: (auc, reason)
    """
    if roc_auc_score is None:
        return None, "sklearn not installed"

    C = y_true_np.shape[1]
    auc_list = []
    for c in range(C):
        col_true = y_true_np[:, c]
        # 至少包含正样本和负样本才能计算
        if (col_true == 1).any() and (col_true == 0).any():
            try:
                auc_c = roc_auc_score(col_true, y_score_np[:, c])
                auc_list.append(auc_c)
            except Exception:
                pass # 跳过计算失败的列

    if len(auc_list) == 0:
        return None, "No valid columns for multi-label AUC (all columns lacked both positive and negative samples)"

    return float(np.mean(auc_list)), "Success (Macro-average)"


# CHANGED: 增加 AUC 原因返回
def evaluate_model_AUC(model, data_loader, device, texts, label_type='single', description="评估中"):
    """
    在给定的数据集上评估模型性能，并计算 AUC。
    - label_type='single'：单标签（含二分类与多分类）
    - label_type='multi' ：多标签多分类
    返回: (accuracy, correct, total, auc, auc_reason)
    """
    model.eval()
    correct = 0
    total = 0
    images_seen = 0
    num_classes = len(texts)

    # 为 AUC 累积容器
    single_y_true = []
    single_y_score = []   # (N, C) 概率（softmax）
    multi_y_true = []     # (N, C) 0/1 多热
    multi_y_score = []    # (N, C) 概率（sigmoid）

    with torch.no_grad():
        text_features = model.encode_text(texts)
        text_features = F.normalize(text_features, dim=-1)

        for images, labels in tqdm(data_loader, desc=description):
            if images is None or images.nelement() == 0:
                continue

            images = images.to(device, non_blocking=True)
            images_seen += images.shape[0]
            image_features = model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)
            logits = model.logit_scale.exp() * image_features @ text_features.t()  # [B, C]

            if label_type == 'multi':
                # === 多标签评估（原有 top-k 子集准确率） ===
                batch_size = logits.shape[0]
                total += batch_size
                # 概率用于 AUC（sigmoid 独立二分类）
                probs_sigmoid = torch.sigmoid(logits).cpu().numpy()

                for i in range(batch_size):
                    true_labels = labels[i]
                    # labels[i] 为该样本的标签索引集合(tensor)，可能为空
                    if true_labels is None or (hasattr(true_labels, "numel") and true_labels.numel() == 0):
                        # 对于空标签样本：在 ACC 里跳过（与原逻辑一致），在 AUC 里也可以保留为全 0
                        total -= 1
                        continue

                    # --- 原有 top-k 子集准确率 ---
                    num_true_labels = len(true_labels)
                    _, top_k_preds = torch.topk(logits[i], k=num_true_labels)
                    true_labels_set = set(true_labels.cpu().numpy().tolist())
                    pred_labels_set = set(top_k_preds.cpu().numpy().tolist())
                    if true_labels_set.issubset(pred_labels_set):
                        correct += 1

                # --- 多标签 AUC 累积 ---
                # 构造多热真值矩阵
                # 注意：需要与上面 total 的跳过规则区分，这里 AUC 不强制跳过空标签样本（可保留为全 0）
                # 先统一把 labels 变成 list[list[int]]
                batch_true = np.zeros_like(probs_sigmoid, dtype=np.int32)  # [B, C]
                for i in range(logits.shape[0]):
                    tl = labels[i]
                    if tl is not None and (not hasattr(tl, "numel") or tl.numel() > 0):
                        idxs = tl.cpu().numpy().tolist()
                        batch_true[i, idxs] = 1
                multi_y_true.append(batch_true)
                multi_y_score.append(probs_sigmoid)

            else:
                # === 单标签评估（包含二分类与多分类） ===
                labels = labels.to(device, non_blocking=True)
                probs = logits.softmax(dim=-1)  # [B, C]
                _, predictions = torch.max(probs, 1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

                # AUC 累积
                single_y_true.append(labels.cpu().numpy())           # [B]
                single_y_score.append(probs.cpu().numpy())           # [B, C]

    if images_seen == 0:
        raise ValueError('Evaluation loader contains no valid images.')
    if total == 0:
        # CHANGED: 返回 None 的原因
        return 0.0, 0, 0, None, "Total samples is zero"

    accuracy = (correct / total) * 100.0

    # === 计算 AUC ===
    auc = None
    auc_reason = None # CHANGED: 初始化 reason

    if label_type == 'multi':
        if roc_auc_score is None:
            auc_reason = "sklearn not installed"
        elif len(multi_y_true) == 0:
            auc_reason = "No data accumulated for multi-label AUC"
        else:
            y_true_np = np.concatenate(multi_y_true, axis=0)  # (N, C)
            y_score_np = np.concatenate(multi_y_score, axis=0)  # (N, C)
            # 多标签：逐列 ROC-AUC 宏平均（忽略无正/负样本的列）
            # CHANGED: 接收 helper 返回的 reason
            auc, auc_reason = _safe_multilabel_macro_auc(y_true_np, y_score_np)
    else:
        # (Single label)
        if roc_auc_score is None:
            auc_reason = "sklearn not installed"
        elif len(single_y_true) == 0:
            auc_reason = "No data accumulated for single-label AUC"
        else:
            y_true_np = np.concatenate(single_y_true, axis=0)        # (N,)
            y_score_np = np.concatenate(single_y_score, axis=0)      # (N, C)

            if num_classes == 2:
                # 二分类：使用正类（index=1）的概率
                try:
                    auc = roc_auc_score(y_true_np, y_score_np[:, 1])
                    auc_reason = "Success (Binary)"
                except Exception as e:
                    auc_reason = f"Binary AUC failed (e.g., only one class present): {e}"
            else:
                # === (CHANGED) 多分类：手动 OvR 宏平均 ===

                # 需要 one-hot 真值
                y_true_onehot = np.zeros_like(y_score_np, dtype=np.int32)
                y_true_onehot[np.arange(y_true_np.shape[0]), y_true_np] = 1

                # ================= 调试代码 (保留) =================
                print(f"\n[DEBUG] Calculating OvR AUC for {description}")
                print(f"[DEBUG] Total samples accumulated: {y_true_np.shape[0]}")
                print(f"[DEBUG] Unique labels found in y_true_np: {np.unique(y_true_np)}")
                # ================= 调试结束 =================

                auc_list = []
                for c in range(num_classes):
                    col_true = y_true_onehot[:, c]
                    col_score = y_score_np[:, c]

                    # 至少包含正样本(1)和负样本(0)才能计算
                    if (col_true == 1).any() and (col_true == 0).any():
                        try:
                            auc_c = roc_auc_score(col_true, col_score)
                            auc_list.append(auc_c)
                        except Exception:
                            pass # 跳过计算失败的列

                if len(auc_list) == 0:
                    auc = None
                    auc_reason = "Multiclass OvR AUC failed: No valid classes (all classes lacked both positive and negative samples in the validation set)"
                else:
                    auc = float(np.mean(auc_list))
                    auc_reason = f"Success (Multiclass OvR Macro, computed on {len(auc_list)} of {num_classes} classes)"

    # CHANGED: 返回 auc_reason
    return accuracy, correct, total, auc, auc_reason
