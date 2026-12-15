# PRIMED

Medical CLIP Continue Learning

医学图像持续学习的 PRIMED 训练、评估和 RAG 检索实现。

- [运行配置与修复说明](FIXES.md)
- [15 个主实验数据集的网址与本地版本说明](eval_data.md)
- 训练入口：`main.py`
- 检索入口：`RAG_find.py`

## 使用前

需要在本地准备 BiomedCLIP 模型配置、权重、数据集图像和 JSON 标注；开启参考损失时还需要 RAG 参考 CSV / JSON 及其引用的图像。数据和模型权重不包含在仓库中。

通过 `--model_config`、`--model_weights`、`--dataset_roots`、`--json_dir`、`--RAG_dir` 配置路径，详细示例见 `FIXES.md`。不要将账号密码、访问令牌或本地密钥写入代码。

默认任务序列包含 9 个数据集；另一组 6 个数据集需通过 `--dataset_name` 指定，不是默认一次训练全部 15 个。

## 回归测试

在已安装项目依赖和 pytest 的 Python 环境中，从本仓库根目录运行：

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  python -m pytest tests -q -p no:cacheprovider
```

测试使用小型 CPU 模型和临时图像，不下载权重、不访问 Embedding API。它们不替代真实 BiomedCLIP 和完整数据集上的 GPU 实验。
