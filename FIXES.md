# PRIMED 修复与运行说明

更新日期：2026-12-15。修改范围仅为 `CL_med/PRIMED`。
数据集网址仍记录在 `eval_data.md`。

## 已修复的问题

- **DFG 零梯度除零**：平方梯度归一化增加安全分母，并检查非有限梯度；参考 batch 大小为 1 时不再产生 NaN。
- **静态 DFG 梯度累积 / 参考损失丢失**：每步清空梯度，使用 `autograd.grad` 单独估计 precision，再对总损失统一反传。`static_dfg=N` 仅冻结前 N 步平均得到的 precision，不停止后续蒸馏或对比学习。
- **教师目标梯度**：固定教师参数和教师自己的 `logit_scale`，蒸馏目标显式 detach。
- **DataLoader 缓存**：不再使用 `itertools.cycle`；每轮重新遍历 loader，重新采样 / 执行 transform。空 loader 或整轮没有有效样本时明确报错，不死循环。
- **消融配置**：`l2=0`、`dfg=False`、关闭全部参考损失都可训练。全部参考损失关闭后，不加载 RAG；若仍启用 L2，则回退普通 L2，不使用无意义的 Fisher 估计。
- **布尔参数**：`--dfg False`、`--auc False`、`--weight_adjust False` 正确解析；也支持 `true/false`、`yes/no`、`1/0` 和不带值的开启标志。
- **学习率**：在当前 optimizer 更新前设置学习率，第一步就执行 warmup。未传 `lr_list` 时使用 `lr`；单个列表值广播到所有任务，否则要求列表长度与任务数一致。
- **CPU 兼容**：DFG 不再硬编码 `.cuda()`。
- **RAG 模型加载**：统一接收 `get_model()` 的三个返回值。配置错误不再被入口吞掉并伪装成成功退出。
- **坏图处理**：不再递归使用下一张图顶替。默认报错并显示文件路径；显式开启 skip 后警告并丢弃该样本。整份评估集没有有效图像时明确报错。
- **结果隔离**：每次运行使用独立子目录，包含任务序列摘要、seed 和唯一后缀；保存 `run_config.json`。每个完整阶段结束后原子更新结果矩阵，后续任务失败也保留已完成阶段。未评估 / 无法计算的 AUC 写为空值，不伪装为 0。
- **其他一致性**：`feature_mse` 的数值真正作为权重；任务间不再原地修改全局 `RAG_ori_list`；不支持的方法 / 模型在入口拒绝，而不是默默不训练。

## 配置本地模型和数据

不内置任何人的机器路径，主模型配置和权重必须在本地提供。Tokenizer 等依赖由 OpenCLIP 按配置加载，离线运行时需预先准备相应缓存。

1. 准备本地 BiomedCLIP 的 OpenCLIP 配置 JSON（包含 `model_cfg`、`preprocess_cfg`）及权重文件。
2. 准备 `<dataset_name>_annotation.json`，格式沿用原项目：`data.train` / `data.test` 中是 `[relative_image_path, label]`。
3. 用 JSON 配置图像根目录。例如 `roots.json`：

```json
{
  "breakhis": "/path/to/BreakHis/images",
  "chaoyang": "/path/to/chaoyang/images"
}
```

实际图像路径为 `<root>/<split>/<relative_image_path>`。相对 root 路径按 `roots.json` 所在目录解析。训练序列里的每个任务都必须有对应 root。

两任务运行示例（将占位路径替换为真实路径）。在原工作区进入 `CL_med/PRIMED`；单独克隆本仓库时直接使用仓库根目录：

```sh
# 在 PRIMED 目录执行
python main.py \
  --dataset_name 'breakhis&&chaoyang' \
  --model_config /path/to/open_clip_config.json \
  --model_weights /path/to/open_clip_pytorch_model.bin \
  --dataset_roots /path/to/roots.json \
  --json_dir /path/to/JSON \
  --RAG_dir /path/to/RAG/caption_csv/TOP100 \
  --output_dir ./result \
  --run_name example \
  --dfg True --l2 0.5 --auc False
```

也支持以下环境变量：

- `PRIMED_MODEL_CONFIG` / `PRIMED_MODEL_WEIGHTS`
- `PRIMED_DATASET_ROOTS` / `PRIMED_JSON_DIR` / `PRIMED_RAG_DIR`

关闭所有参考损失时可省略 `--RAG_dir`：

```sh
# 在上述命令中增加这些参数；仍需模型、图像根目录及 annotation。
--image_loss 0 --text_loss 0 --ablation_loss_2 0 --ita 0 --feature_mse 0
```

`--image_error raise` 是默认值；若显式设置 `--image_error skip`，坏样本不参与训练 / 评估，评估样本数量可能随坏图数量改变，应留意警告。

## 单独生成 RAG 参考数据

```sh
python RAG_find.py \
  --json-file /path/to/queries.json \
  --pt-file /path/to/embeddings.pt \
  --output-dir /path/to/retrieval_output \
  --api-url http://localhost:8000/embeddings \
  --embedding-model your-local-embedding-model \
  --model-config /path/to/open_clip_config.json \
  --model-weights /path/to/open_clip_pytorch_model.bin \
  --stages ABC
```

API 配置也可通过 `PRIMED_EMBEDDING_API_URL` / `PRIMED_EMBEDDING_MODEL` 提供。`--stages A` 不加载 CLIP，但仍需要 Embedding API 和检索语料。

## 回归测试及边界

在安装了项目依赖和 pytest 的环境中，进入 PRIMED 目录（单独克隆时即仓库根目录）运行：

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  python -m pytest tests -q -p no:cacheprovider
```

测试使用小型 CPU 模型、临时图像与 stub 模型加载 / 检索接口，不下载模型，不访问 Embedding API。覆盖训练开关组合、静态 DFG、教师梯度、零梯度、单样本参考 batch、数据迭代、坏图、CLI、结果隔离及两任务训练 / 评估链路。

**不声称已经完成真实 BiomedCLIP + 15 数据集的 GPU 训练。** 修复会改变实际优化过程，旧实验数字不能直接视为修复后结果。

多标签 ACC 仍保留原代码按真实标签数量取 top-k 的评估口径，本次没有擅自切换为阈值化准确率；这不是标准阈值化多标签 ACC。AUC 保持原有宏平均口径，文件保存更多小数位。
