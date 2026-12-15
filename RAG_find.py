# -*- coding: utf-8 -*-
import requests
import json
import pandas as pd
import torch
from tqdm import tqdm
import os
import argparse
from torch.nn import functional as F
from get_model import get_model
from PIL import Image, ImageFile
from rank_bm25 import BM25Okapi

# Pillow configuration to allow loading of potentially truncated or corrupted image files, enhancing robustness
ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- 1. Configuration Parameters ---

# API Configuration (for getting text embeddings)
API_URL = os.environ.get('PRIMED_EMBEDDING_API_URL', '')
MODEL_NAME = os.environ.get('PRIMED_EMBEDDING_MODEL', '')

# Search Process Configuration
TOP_K_CLIP_PER_CAPTION = 3

# --- 2. Helper Functions ---

def get_embedding(text: str, api_url: str, model_name: str) -> torch.Tensor | None:
    """Gets text embedding from a local API."""
    if not isinstance(text, str) or not text.strip():
        print("Error: Input caption is empty or not a string.")
        return None
    headers = {"Content-Type": "application/json"}
    data = {"model": model_name, "input": text}
    try:
        response = requests.post(api_url, headers=headers, data=json.dumps(data), timeout=60)
        response.raise_for_status()
        result = response.json()
        if 'data' in result and len(result['data']) > 0 and 'embedding' in result['data'][0]:
            embedding_list = result['data'][0]['embedding']
            return torch.tensor(embedding_list, dtype=torch.float32)
        else:
            print(f"Error: API response format is incorrect. Response content: {result}")
            return None
    except requests.exceptions.RequestException as e:
        print(f"Error: Network error when calling Embedding API: {e}")
        return None
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Error: Failed to parse API response: {e}")
        return None

def load_data_from_pt_file(pt_file_path: str) -> tuple[torch.Tensor | None, list, list]:
    """Loads embeddings, image paths, and captions from a .pt file."""
    if not os.path.isfile(pt_file_path):
        print(f"Error: File '{pt_file_path}' does not exist or is not a valid file.")
        return None, [], []
    print(f"Loading data from file '{pt_file_path}'...")
    all_embeddings, all_image_paths, all_captions = [], [], []
    try:
        data_batch = torch.load(pt_file_path, map_location='cpu')
        for item in tqdm(data_batch, desc=f"Processing entries in '{os.path.basename(pt_file_path)}'"):
            if isinstance(item, dict) and all(k in item for k in ['embedding', 'image_path', 'caption']):
                all_embeddings.append(item['embedding'])
                all_image_paths.append(item['image_path'])
                all_captions.append(item['caption'])
            else:
                tqdm.write(f"Warning: A malformed entry was found in the file and skipped.")
    except Exception as e:
        print(f"Error: An error occurred while loading or processing '{pt_file_path}': {e}")
        return None, [], []
    if not all_embeddings:
        print("Error: No valid data could be loaded from the specified .pt file.")
        return None, [], []
    corpus_embeddings = torch.stack(all_embeddings)
    print(f"Database loaded successfully! Total records loaded: {len(all_image_paths)}.")
    return corpus_embeddings, all_image_paths, all_captions

# --- 3. Core Search Logic ---

def rerank_with_clip(
    query_caption: str, candidate_image_paths: list, clip_model, clip_tokenizer, clip_preprocess, device: torch.device
) -> list[float]:
    """Reranks a list of candidate images against a query caption using CLIP."""
    if not candidate_image_paths:
        return []

    print(f"Starting CLIP Rerank for {len(candidate_image_paths)} candidate images...")

    # A reasonable batch size can be adjusted based on GPU memory. 512 is often efficient for 48GB.
    batch_size = 512

    # Pre-process the text query once.
    text_tensor = clip_tokenizer([query_caption]).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tensor)
        text_features = F.normalize(text_features, p=2, dim=-1)

    all_clip_scores = []

    with tqdm(total=len(candidate_image_paths), desc="CLIP Reranking (Batched)") as pbar:
        # Process images in batches.
        for i in range(0, len(candidate_image_paths), batch_size):
            batch_paths = candidate_image_paths[i:i + batch_size]

            images, valid_indices_in_batch = [], []
            for j, path in enumerate(batch_paths):
                try:
                    image = Image.open(path).convert("RGB")
                    images.append(clip_preprocess(image))
                    valid_indices_in_batch.append(j) # Record index of valid image within the batch
                except Exception as e:
                    tqdm.write(f"Warning: Could not read or process image '{path}', skipping. Error: {e}")

            if not images:
                # Fill with zero scores if the entire batch is invalid
                all_clip_scores.extend([0.0] * len(batch_paths))
                pbar.update(len(batch_paths))
                continue

            image_tensor = torch.stack(images).to(device)

            with torch.no_grad():
                image_features = clip_model.encode_image(image_tensor)
                image_features = F.normalize(image_features, p=2, dim=-1)

                # Calculate similarity scores for the current batch
                batch_clip_scores = (image_features @ text_features.T).squeeze().cpu().tolist()

            # Create a list of zero scores for the current batch size
            final_batch_scores = [0.0] * len(batch_paths)

            # Handle the case where batch size is 1 and the result is not a list
            if not isinstance(batch_clip_scores, list):
                batch_clip_scores = [batch_clip_scores]

            # Place calculated scores at the correct positions to handle image loading failures
            for idx, score in zip(valid_indices_in_batch, batch_clip_scores):
                final_batch_scores[idx] = score

            all_clip_scores.extend(final_batch_scores)
            pbar.update(len(batch_paths))

    print("CLIP Rerank finished.")
    return all_clip_scores

# ==============================================================================
# vvvvvvvvvvvvvv 【MODIFIED CORE FUNCTION WITH STAGE CONTROL】 vvvvvvvvvvvvvvv
# ==============================================================================
def search_and_save(
    query_caption: str, query_json_item: dict, query_index: int, total_queries: int, device: torch.device,
    corpus_embeddings: torch.Tensor, corpus_image_paths: list, corpus_captions: list, base_output_dir: str,
    clip_model, clip_tokenizer, clip_preprocess, top_k: int, stages: str,
    api_url=None, embedding_model=None,
):
    print(f"\n[{query_index}/{total_queries}] Generating Embedding for query: '{query_caption}'")
    query_embedding = get_embedding(
        query_caption, API_URL if api_url is None else api_url,
        MODEL_NAME if embedding_model is None else embedding_model,
    )
    if query_embedding is None:
        print(f"Task [{query_index}] failed: could not get query embedding.")
        return
    query_embedding = F.normalize(query_embedding.to(device).unsqueeze(0), p=2, dim=1)
    print("Embedding generated successfully.")

    # --- Stage A: Initial Filtering based on Text Embedding ---
    print("--- Stage A: Calculating text embedding similarity... ---")
    batch_size = 8192
    num_embeddings = len(corpus_embeddings)
    all_scores = torch.zeros(num_embeddings, device='cpu')
    with tqdm(total=num_embeddings, desc=f"Batch calculating text similarity (Query {query_index})", leave=False) as pbar:
        for i in range(0, num_embeddings, batch_size):
            end_index = min(i + batch_size, num_embeddings)
            batch = corpus_embeddings[i:end_index]
            batch_gpu = F.normalize(batch.to(device), p=2, dim=1)
            similarity_scores = F.cosine_similarity(query_embedding, batch_gpu, dim=1)
            all_scores[i:end_index] = similarity_scores.cpu()
            pbar.update(len(batch))

    unique_scores_ascending = torch.unique(all_scores, sorted=True)
    unique_scores = torch.flip(unique_scores_ascending, dims=[0])

    k_unique = min(top_k, len(unique_scores))
    if k_unique == 0:
        print("Warning: Candidate set is empty, skipping this query.")
        return
    score_threshold = unique_scores[k_unique - 1]
    candidate_indices = torch.where(all_scores >= score_threshold)[0]

    initial_results = [{'text_similarity_score': all_scores[idx].item(), 'image_path': corpus_image_paths[idx], 'caption': corpus_captions[idx]} for idx in candidate_indices]
    results_df = pd.DataFrame(initial_results)
    print(f"Stage A completed, found {len(results_df)} candidates.")

    # --- Conditional Execution for Stage B ---
    if 'B' not in stages:
        print("Execution ends after Stage A. Sorting results by text similarity score.")
        final_results_df = results_df.sort_values(by='text_similarity_score', ascending=False).head(top_k)
    else:
        # --- Stage B: Rerank with CLIP ---
        print("\n--- Stage B: Reranking with CLIP... ---")
        if results_df.empty:
            print("No candidates from Stage A to rerank, skipping query.")
            return
        candidate_image_paths = results_df['image_path'].tolist()
        clip_similarity_scores = rerank_with_clip(query_caption, candidate_image_paths, clip_model, clip_tokenizer, clip_preprocess, device)
        results_df['clip_similarity_score'] = clip_similarity_scores
        print("Stage B (CLIP Rerank) completed.")

        # --- Conditional Execution for Stage C ---
        if 'C' not in stages:
            print("Execution ends after Stage B. Sorting results by CLIP similarity score.")
            sorted_df = results_df.sort_values(by='clip_similarity_score', ascending=False)
            grouped_df = sorted_df.groupby('caption', group_keys=False).head(TOP_K_CLIP_PER_CAPTION)
            final_results_df = grouped_df.head(top_k)
        else:
            # --- Stage C: Grouping and BM25 Refinement ---
            print("\n--- Stage C: Grouping, filtering, and BM25 refinement... ---")
            sorted_df = results_df.sort_values(by='clip_similarity_score', ascending=False)
            grouped_df = sorted_df.groupby('caption', group_keys=False).head(TOP_K_CLIP_PER_CAPTION)

            print(f"Checking result count for BM25 refinement (Threshold: {top_k})...")
            if len(grouped_df) > top_k:
                print(f"Results after grouping ({len(grouped_df)}) exceed {top_k}, initiating BM25 refinement.")
                corpus = grouped_df['caption'].tolist()
                tokenized_corpus = [doc.split(" ") for doc in corpus]
                tokenized_query = query_caption.split(" ")
                bm25 = BM25Okapi(tokenized_corpus)
                bm25_scores = bm25.get_scores(tokenized_query)
                grouped_df['bm25_score'] = bm25_scores
                top_k_df = grouped_df.nlargest(top_k, 'bm25_score')
                final_results_df = top_k_df.sort_values(by='clip_similarity_score', ascending=False)
                print(f"BM25 refinement complete. Results reduced to {len(final_results_df)} and re-sorted by CLIP score.")
            else:
                print(f"Results after grouping ({len(grouped_df)}) do not exceed {top_k}, no BM25 refinement needed.")
                final_results_df = grouped_df.sort_values(by='clip_similarity_score', ascending=False)

    # --- Final Processing and Saving ---
    final_results_df = final_results_df.reset_index(drop=True)
    final_results_df['rank'] = final_results_df.index + 1

    # Define columns for the output CSV, conditionally adding scores from executed stages
    output_columns = ['rank', 'text_similarity_score', 'image_path', 'caption']
    if 'clip_similarity_score' in final_results_df.columns:
        output_columns.insert(1, 'clip_similarity_score')
    if 'bm25_score' in final_results_df.columns:
        output_columns.insert(2, 'bm25_score')

    final_results_df = final_results_df.reindex(columns=output_columns)

    # --- Save Results ---
    key = list(query_json_item.keys())[0]
    output_dir = os.path.join(base_output_dir, key)
    os.makedirs(output_dir, exist_ok=True)

    csv_output_path = os.path.join(output_dir, f"{query_index}.csv")
    json_output_path = os.path.join(output_dir, f"{query_index}.json")
    try:
        final_results_df.to_csv(csv_output_path, index=False, encoding='utf-8-sig')
        print(f"Success! Top results saved to: '{csv_output_path}'")
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(query_json_item, f, indent=4, ensure_ascii=False)
        print(f"Query content saved to: '{json_output_path}'")
    except Exception as e:
        print(f"Error: An error occurred while saving files: {e}")
# ==============================================================================
# ^^^^^^^^^^^^^^^^ 【END OF MODIFIED CORE FUNCTION】 ^^^^^^^^^^^^^^^^
# ==============================================================================

# --- 4. Main Execution Flow ---

def main(args):
    if not args.api_url or not args.embedding_model:
        raise ValueError('Specify --api-url and --embedding-model (or PRIMED_EMBEDDING_API_URL / PRIMED_EMBEDDING_MODEL).')
    if not args.api_url.startswith(('http://', 'https://')):
        raise ValueError('--api-url must be an HTTP(S) embedding endpoint.')
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive.')
    if not args.output_dir:
        raise ValueError('Specify --output-dir for retrieval results.')
    for path in (args.json_file, args.pt_file):
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f'Missing retrieval input: {path!r}')
    print("--- Starting Batch Image-Text Similarity Search Task ---")
    print(f"--- Running stages: {args.stages} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Biomed CLIP only if needed
    model, tokenizer, val_preprocess = None, None, None
    if 'B' in args.stages:
        print("Loading Biomed CLIP model for Stage B...")
        model, tokenizer, val_preprocess = get_model(
            'biomed_clip', config_path=args.model_config,
            weight_path=args.model_weights, device=device,
        )
        model.eval()
        print("Biomed CLIP model loaded successfully.")

    try:
        with open(args.json_file, 'r', encoding='utf-8') as f:
            queries_data = json.load(f)
        print(f"Successfully read {len(queries_data)} queries from '{args.json_file}'.")
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"Error reading JSON file '{args.json_file}': {e}") from e

    corpus_embeddings, corpus_image_paths, corpus_captions = load_data_from_pt_file(args.pt_file)
    if corpus_embeddings is None:
        raise RuntimeError('Task aborted because the embedding database could not be loaded.')

    total_queries = len(queries_data)
    for i, query_item in enumerate(queries_data):
        query_index = i + 1
        if not query_item or not query_item.values():
            print(f"Warning: Query item at index {i} is empty, skipping.")
            continue

        query_caption = list(query_item.values())[0]
        search_and_save(
            query_caption=query_caption, query_json_item=query_item, query_index=query_index, total_queries=total_queries,
            device=device, corpus_embeddings=corpus_embeddings, corpus_image_paths=corpus_image_paths,
            corpus_captions=corpus_captions, base_output_dir=args.output_dir, clip_model=model,
            clip_tokenizer=tokenizer, clip_preprocess=val_preprocess, top_k=args.top_k, stages=args.stages,
            api_url=args.api_url, embedding_model=args.embedding_model,
        )
    print("\n--- All tasks completed ---")

def build_parser():
    parser = argparse.ArgumentParser(description="Batch similarity search with controllable stages (A: Embedding, B: CLIP Rerank, C: BM25 Refinement).")
    parser.add_argument('--json-file', type=str, default='', help='Path to the JSON file containing query list.')
    parser.add_argument('--pt-file', type=str, default='', help='Full path to the .pt embedding file.')
    parser.add_argument('--output-dir', type=str, default='', help='Base directory to save all output results.')
    parser.add_argument('--top-k', type=int, default=100, help='Top K value for initial text similarity filtering and the upper limit for BM25 refinement.')
    # --- NEW ARGUMENT FOR STAGE CONTROL ---
    parser.add_argument('--stages', type=str, default='ABC', choices=['A', 'AB', 'ABC'], help="Define which stages of the search pipeline to run. 'A': Embedding search only. 'AB': Embedding + CLIP rerank. 'ABC': Full pipeline with BM25.")
    parser.add_argument('--model-config', default=None, help='Local OpenCLIP model config (or PRIMED_MODEL_CONFIG).')
    parser.add_argument('--model-weights', default=None, help='Local checkpoint (or PRIMED_MODEL_WEIGHTS).')
    parser.add_argument('--api-url', default=API_URL, help='Embedding API URL (or PRIMED_EMBEDDING_API_URL).')
    parser.add_argument('--embedding-model', default=MODEL_NAME, help='Embedding model name (or PRIMED_EMBEDDING_MODEL).')
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
