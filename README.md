# PRIMED

Medical CLIP Continual Learning

PRIMED training, evaluation, and RAG retrieval for continual learning with medical images.

- [Dataset URLs and local version information](eval_data.md)
- Training entry point: `main.py`
- Retrieval entry point: `RAG_find.py`

## Prerequisites

Prepare the BiomedCLIP model configuration and weights, dataset images, and JSON annotations locally. When reference losses are enabled, you also need the RAG reference CSV/JSON files and the images they reference. Datasets and model weights are not included in this repository.

The main model configuration and checkpoint must be local files. OpenCLIP loads tokenizers and other dependencies according to the model configuration; prepare the corresponding caches before running offline. Never commit account passwords, access tokens, or private keys.

The default task sequence contains nine datasets. Use `--dataset_name` to select the other six-dataset sequence; the default configuration does not train all 15 datasets in one run.

## Configure Model and Data Paths

1. Prepare the local BiomedCLIP OpenCLIP configuration JSON, containing `model_cfg` and `preprocess_cfg`, and its checkpoint.
2. Prepare `<dataset_name>_annotation.json` for each task. Entries in `data.train` and `data.test` use the format `[relative_image_path, label]`.
3. Create an image-root mapping such as `roots.json`:

```json
{
  "breakhis": "/path/to/BreakHis/images",
  "chaoyang": "/path/to/chaoyang/images"
}
```

Images are loaded from `<root>/<split>/<relative_image_path>`. Relative root paths are resolved against the directory containing `roots.json`. Every task in the training sequence must have a configured image root.

## Training

Run the following example from the PRIMED directory, replacing the placeholder paths with your actual files and directories. In the original workspace, this is `CL_med/PRIMED`; in a standalone clone, it is the repository root.

```sh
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

The following environment variables are also supported:

- `PRIMED_MODEL_CONFIG` / `PRIMED_MODEL_WEIGHTS`
- `PRIMED_DATASET_ROOTS` / `PRIMED_JSON_DIR` / `PRIMED_RAG_DIR`

You may omit `--RAG_dir` when all reference losses are disabled. Add these options to the training command; the model, image roots, and annotations are still required:

```sh
--image_loss 0 --text_loss 0 --ablation_loss_2 0 --ita 0 --feature_mse 0
```

The default `--image_error raise` policy reports unreadable images as errors. With `--image_error skip`, unreadable samples are dropped rather than replaced by other samples. Review the warnings because this can change the number of evaluated samples.

Each run writes its results to a separate directory under `--output_dir`, together with `run_config.json`. Result matrices are saved after each completed training/evaluation stage.

## Generate RAG Reference Data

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

The embedding API can also be configured through `PRIMED_EMBEDDING_API_URL` and `PRIMED_EMBEDDING_MODEL`. `--stages A` does not load CLIP, but still requires the embedding API and retrieval corpus.

## Regression Tests

From the repository root, run the following command in a Python environment with the project dependencies and pytest installed:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  python -m pytest tests -q -p no:cacheprovider
```

The tests use small CPU models and temporary images. They do not download checkpoints or access the embedding API, and they do not replace GPU experiments with the actual BiomedCLIP model and complete datasets.
