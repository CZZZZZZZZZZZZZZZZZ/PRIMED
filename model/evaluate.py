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




# CHANGED: 评估函数现在可以处理两种标签类型
def evaluate_model(model, data_loader, device, texts, label_type='single', description="评估中"):
    """
    在给定的数据集上评估模型性能的辅助函数。
    根据 label_type 支持单标签和多标签评估。
    """
    model.eval()
    correct = 0
    total = 0
    images_seen = 0
    num_classes = len(texts)

    with torch.no_grad():
        text_features = model.encode_text(texts)
        text_features = F.normalize(text_features, dim=-1)

        for images, labels in tqdm(data_loader, desc=description):
            if images is None  or images.nelement() == 0:
                continue

            images = images.to(device, non_blocking=True)
            images_seen += images.shape[0]
            # 根据标签类型，决定如何处理 labels 和计算指标

            image_features = model.encode_image(images)
            image_features = F.normalize(image_features, dim=-1)
            logits = model.logit_scale.exp() * image_features @ text_features.t()

            # --- CHANGED: 核心逻辑分支 ---
            if label_type == 'multi':
                # 多标签评估逻辑
                total += len(labels)
                for i in range(logits.shape[0]):
                    true_labels = labels[i]
                    if true_labels.numel() == 0:
                        total -= 1
                        continue

                    num_true_labels = len(true_labels)
                    _, top_k_preds = torch.topk(logits[i], k=num_true_labels)

                    true_labels_set = set(true_labels.cpu().numpy())
                    pred_labels_set = set(top_k_preds.cpu().numpy())

                    if true_labels_set.issubset(pred_labels_set):
                        correct += 1
            else:
                # 单标签评估逻辑 (原始逻辑)
                labels = labels.to(device, non_blocking=True)
                probs = logits.softmax(dim=-1)
                _, predictions = torch.max(probs, 1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

    if images_seen == 0:
        raise ValueError('Evaluation loader contains no valid images.')
    if total == 0:
        return 0.0, 0, 0

    accuracy = (correct / total) * 100
    return accuracy, correct, total
