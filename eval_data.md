# PRIMED Dataset URLs

Compiled on **December 15, 2026**.

This document records the **release and download URLs for the 15 main PRIMED datasets** in Sections 1 and 2, and retains information about extended experiments, reference data, and local preprocessing. The task list is based on the launch scripts and saved training results in `Biomed_CLIP_group`, rather than treating every file in the data directories as training data.

- **Main experiments: 15 datasets**, comprising nine HieraMedTransfer tasks and six MedXtreme tasks.
- **Extended experiments: three datasets**, Br35H, ORAL, and SARS-COV-2, which appear as training tasks in the saved rebuttal result matrices.
- **Reference and replay data** are listed separately: the medical RAG image-text corpus, fixed medical references, natural-image reference text, GIFT synthetic data, and iCaRL exemplars.
- **Not counted as recorded training tasks:** `odir5k` and `aod+odir5k`. The loaders support them, but they do not appear as training tasks in the currently saved results.
- This document covers traceable fine-tuning and reference data for this project, **not the complete historical pretraining corpora of the loaded foundation models**.

> **Public availability does not imply unrestricted use.** Some datasets require an account, an access application, or acceptance of research-use terms. They should not all be described as unrestricted open-source data. Links below prioritize publishers, author repositories, or explicitly identified mirrors. Complete packages have not been downloaded in bulk; consult the source pages for access and usage conditions.
>
> **Public source data is not the same as the locally processed version.** Local renaming, frame extraction, label mappings, and JSON splits are not automatically included in the original releases. Ambiguous names and unconfirmed source versions are marked explicitly; a candidate URL is not presented as a verified exact match.

## Confirmed ISIC Source

- **Project task name:** `isic2024`
- **Source actually used:** the Kaggle mirror **All ISIC data (20240629)**, published by `tomooinubushi`.
- **Dataset URL:** <https://www.kaggle.com/datasets/tomooinubushi/all-isic-data-20240629>
- **Confirmation:** On **December 15, 2026**, the project owner confirmed that the previously listed candidate mirror was the source used. It is therefore no longer marked as an unconfirmed source.
- **Version distinction:** Do not confuse this mirror with the official ISIC 2024 competition package. The local project uses a processed 33-class dataset and its own JSON splits. Confirmation of the source does not imply an image-by-image comparison of the public package and local data.

## 1. Main Experiment I: HieraMedTransfer (Nine Datasets)

| Task name in code | Dataset / locally used content | Public download source | Access and version notes |
|---|---|---|---|
| `ranzcr` | RANZCR CLiP: catheter and line placement in chest X-rays; 11 multi-label outputs | [Official Kaggle competition data](https://www.kaggle.com/competitions/ranzcr-clip-catheter-line-classification/data) | Sign in and accept the competition rules to obtain the images and `train.csv`. The submission template is not ground-truth annotation. |
| `chexchonet` | CheXchoNet: chest X-rays with echocardiography-related annotations; locally organized into four classes using combinations of `slvh` and `dlv` | [Official PhysioNet release v1.0.0](https://physionet.org/content/chexchonet/1.0.0/) | **Controlled access.** Complete the account credentialing and data-use requirements listed on PhysioNet; anonymous direct downloads are not guaranteed. |
| `pd` | COVID19, pneumonia and normal chest X-ray PA dataset; locally used as COVID / normal / pneumonia classification | [Original Mendeley Data release v1](https://data.mendeley.com/datasets/jctsfj2sfn/1) | Download the data from this release. The local source folder is `COVID19_Pneumonia_Normal_Chest_Xray_PA_Dataset`, not the separate binary Chest X-Ray Pneumonia dataset. |
| `breakhis` | BreaKHis breast histopathology; locally grouped into benign / malignant classes | [Official UFPR release and download page](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) | Use the BreaKHis image package and retain patient identifiers and magnification information. |
| `chaoyang` | Chaoyang colorectal histopathology images; four classes | [Authors' dataset page](https://bupt-ai-cz.github.io/HSA-NRL/) · [Authors' GitHub repository and data information](https://github.com/bupt-ai-cz/HSA-NRL) | Follow the download instructions on the authors' pages. The repository specifies restrictions on commercial use and redistribution. |
| `nucls` | **Actually the 160×160 subset of GasHisSDB**, with Normal / Abnormal classes | [Authors' GasHisSDB release on Figshare](https://figshare.com/articles/dataset/GasHisSDB/15066147) | **Do not substitute NuCLS based on the task name.** The local conversion script explicitly reads `NuCLS/GasHisSDB/160`; the public package also contains other image sizes. |
| `eyepacs` | EyePACS diabetic retinopathy; five classes; the local project uses a resized version | [Hugging Face package matching the local cache](https://huggingface.co/datasets/bumbledeep/eyepacs) · [Upstream resized data](https://www.kaggle.com/datasets/tanlikesmath/diabetic-retinopathy-resized) · [Original competition](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/data) | Prefer `bumbledeep/eyepacs` when reproducing the current inputs; the local cache records this repository ID. It is not equivalent to directly using the original full-resolution competition package. |
| `airogs` | Rotterdam EyePACS AIROGS glaucoma screening; locally used as NRG / RG classification | [Official challenge information](https://airogs.grand-challenge.org/data-and-challenge/) · [Zenodo data record](https://zenodo.org/records/5793241) | The Zenodo record is documented here as requiring restricted file access; follow the access instructions on the source page. The local project reorganizes the public training portion into train / val / test splits. |
| `farfum-rop` | FARFUM-RoP retinopathy of prematurity; locally used as normal / pre_plus / plus classification | [Authors' Figshare collection](https://figshare.com/collections/FARFUM-RoP/6721269) · [Original data paper and data availability](https://www.nature.com/articles/s41597-024-03897-7) | Obtain the patient image packages and labels. Local source materials include `patient01`–`patient68` and `Dataset_Labels.xlsx`. |

## 2. Main Experiment II: MedXtreme (Six Datasets)

| Task name in code | Dataset / locally used content | Public download source | Access and version notes |
|---|---|---|---|
| `aod` | Augemnted Ocular Diseases / Augmented Ocular Diseases; eight fundus-image classes | [Publisher's Kaggle page](https://www.kaggle.com/datasets/nurmukhammed7/augemnted-ocular-diseases) | `augemnted` is the spelling in the original URL and local archive name. This task uses **AOD**, not `odir5k` or `aod+odir5k`. |
| `bmc` | Bone Marrow Cell Classification / Bone-Marrow-Cytomorphology_MLL; 21 classes | [Original TCIA collection](https://www.cancerimagingarchive.net/collection/bone-marrow-cytomorphology_mll/) · [Original dataset DOI](https://doi.org/10.7937/TCIA.AXH3-T579) · [HF package matching the local cache](https://huggingface.co/datasets/ekim15/bone_marrow_cell_dataset) | The local conversion script reads HF parquet files, and the cache records `ekim15/bone_marrow_cell_dataset`. Packaging and splits may differ between the TCIA release and the mirror. |
| `isic2024` | All ISIC data (20240629); the local version contains 33 skin-image classes and 81,722 records | [Kaggle mirror actually used: All ISIC data (20240629)](https://www.kaggle.com/datasets/tomooinubushi/all-isic-data-20240629) | **The project owner confirmed this mirror was used.** Use this URL as the project source. Local JSON files define the train / val / test splits; do not replace this source with the official ISIC 2024 competition package. |
| `nctcrche100k` | NCT-CRC-HE-100K colorectal histopathology tissue patches; nine classes | [Authors' original Zenodo release](https://zenodo.org/records/1214456) · [HF mirror referenced by the local download script](https://huggingface.co/datasets/DykeF/NCTCRCHE100K) | The current conversion script reads the color-normalized `NCT-CRC-HE-100K-png` data. Do not substitute `NONORM` or the separate `CRC-VAL-HE-7K` dataset for these 100K images. |
| `NIH-Chest-X-ray-dataset` | NIH ChestX-ray14 / ChestX-ray8; locally encoded as 14 disease labels plus `No Finding`, for 15 outputs | [Official Google Cloud hosting and download instructions](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) · [NIH data on Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/data) | Obtain the images and `Data_Entry_2017.csv`. Use annotation `class_names` as the authority for local label mappings; 15 outputs do not mean 15 diseases. |
| `PITVIS` | PitVis-2023 pituitary surgery endoscopy videos and step annotations; locally converted to frames with 15 classes | [Authors' HF dataset repository](https://huggingface.co/datasets/UCL-WEISS/PitVis-2023) · [Authors' GitHub repository](https://github.com/dreets/pitvis) | The local cache records this HF repository. Obtain the videos and step annotations, then extract frames according to the local pipeline. The authors' data card lists CC BY-NC-ND 4.0; read the complete terms before use. |

## 3. Recorded Extended Experiments (Three Datasets)

These tasks appear in training results under `Biomed_CLIP_group/result/rebuttal/`. They are **not part of the default nine-task PRIMED sequence**. The current PRIMED path mappings and class prompts do not fully cover these extensions, so additional configuration is required.

| Task name in code | Dataset / locally used content | Public download source | Access and version notes |
|---|---|---|---|
| `Br35H` | Br35H: Brain Tumor Detection 2020; locally used as no / yes MRI classification | [Author's Kaggle page](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) | The local version has 3,000 records with renamed images and new splits. This task uses classification labels, not tumor-localization annotations. |
| `oral` | ORAL: six classes named Calculus, Data caries, Gingivitis, Mouth Ulcer, Tooth Discoloration, and hypodontia | [Public dataset with the same name / candidate source](https://www.kaggle.com/datasets/salman69sajid/oral-diseases) | **The original release version remains unconfirmed.** Only processed images, JSON files, and label descriptions are available locally. No source manifest sufficient to establish image-level correspondence was retained, so downloading this release is not guaranteed to reproduce the local samples immediately. |
| `SARS-COV-2` | SARS-CoV-2 CT-scan Dataset; COVID / non-COVID classification | [Publisher's Kaggle page](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset) | The project uses renamed images and local splits. Check class order against the local JSON label descriptions. |

## 4. Local Annotation Counts

The table below lists **record counts** in `/home/dataset2/czz_data/med_CL/JSON/*_annotation.json`, solely to identify the local data versions used by this project. These are not official release counts, and records are not guaranteed to represent unique images. Do not assume that downloading the original data will automatically produce the same counts.

| Experiment group | Task name | train | val | test |
|---|---|---:|---:|---:|
| Main I | `ranzcr` | 26,932 | 3,366 | 3,367 |
| Main I | `chexchonet` | 57,271 | 7,159 | 7,159 |
| Main I | `pd` | 3,660 | 456 | 459 |
| Main I | `breakhis` | 6,327 | 790 | 791 |
| Main I | `chaoyang` | 4,926 | 616 | 618 |
| Main I | `nucls` | 26,627 | 3,328 | 3,329 |
| Main I | `eyepacs` | 28,086 | 3,511 | 3,511 |
| Main I | `airogs` | 81,153 | 10,144 | 10,145 |
| Main I | `farfum-rop` | 1,226 | 153 | 154 |
| Main II | `aod` | 11,847 | 1,477 | 1,489 |
| Main II | `bmc` | 137,092 | 17,146 | 17,135 |
| Main II | `isic2024` | 65,360 | 8,203 | 8,159 |
| Main II | `nctcrche100k` | 79,994 | 10,002 | 10,004 |
| Main II | `NIH-Chest-X-ray-dataset` | 89,696 | 11,212 | 11,212 |
| Main II | `PITVIS` | 96,006 | 12,002 | 12,010 |
| Extended | `Br35H` | 2,400 | 300 | 300 |
| Extended | `oral` | 9,852 | 1,229 | 1,239 |
| Extended | `SARS-COV-2` | 1,984 | 247 | 250 |

## 5. Reference, Retrieval, and Replay Data

The resources below are not additional downstream classification tasks. Whether they contribute to the loss depends on the selected method. **No fictional one-click download links are provided for local derived files without evidence of a public release.**

| Data / local file | Purpose | Public upstream source | Additional requirements for reproduction |
|---|---|---|---|
| Local `open_pmc_18M/pmc_18M` medical image-text corpus and `RAG/Embedding/17M_all.pt` | Candidate corpus for PRIMED medical retrieval. Local manuscript materials describe PubMed article collection, figure splitting, caption processing, and embedding construction. | [PubMed Central Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) · [PMC bulk-download information](https://pmc.ncbi.nlm.nih.gov/tools/ftp/) · [BIOMEDICA authors' project](https://biomedica.cs.stanford.edu/) | **No verified public download URL was found for the local approximately 18M processed version or its embedding file.** These links identify upstream sources and a related processing project, not the exact local corpus. Preserve or release the project's image manifest, processing scripts, captions, and index version. Do not present other public PMC-OA, PMC-15M, or BIOMEDICA versions as identical. |
| `RAG/caption_csv/TOP100/` | Image-text references selected by PRIMED according to domains and previously learned tasks | Derived from the medical image-text corpus above; retrieval entry point: `RAG_find.py` | Requires the retrieval corpus, query text in `label_text.json`, retrieval/reranking settings, and the JSON paired with each CSV. No separate public package was identified. |
| `RAG/RAGmed_ref.csv` | Fixed medical reference samples used by related baselines or uniform-reference variants | A derived subset of the PMC medical image-text corpus above | The current CSV contains 87,000 records. The referenced images and captions are also required; the CSV alone is not the image dataset. |
| `RAG/normal_ref.csv`, with paths such as `cc_data/val/...` | Natural-image reference text used by implementations such as ZSCL and SND. Loading it in a shared entry point does not mean every method uses it in its loss. | [Official Conceptual Captions release](https://ai.google.com/research/ConceptualCaptions/) · [Google authors' project](https://github.com/google-research-datasets/conceptual-captions) | Loader names and paths suggest a Conceptual Captions reference subset, but **the exact source and version still require verification against the original manifest**. The local CSV contains 5,910 records; original web image URLs may expire. The current PRIMED implementation primarily uses RAG-paired text rather than treating this subset as a new classification task. |
| `RAG/caption_csv/t2i/gift.csv` | Synthetic images and text used by the GIFT baseline | Generated by `../Biomed_CLIP_group/t2i.py` and organized by `RAG/caption_csv/t2i/merge.py` | The current CSV contains 2,195 records. This is **generated data, not another public real-image dataset**. Reproduction requires the prompts, generation model, random seed, generation settings, and actual outputs. |
| `RAG/caption_csv/icarl/` | Exemplars / replay samples selected by iCaRL from previously learned training tasks | Corresponding training datasets in Sections 1–3; project script: `../Biomed_CLIP_group/herd_get.py` | No additional public dataset is needed. Reproduction requires the same training splits, feature model, and exemplar-selection configuration. |

## 6. Names and Versions to Align Before Use

1. **The `nucls` task does not use the original NuCLS database.** The local `task1/patho/NuCLS/try.py` script reads `GasHisSDB/160`, which is why this document links to GasHisSDB.
2. **`aod` is not `odir5k`.** The local AOD archive is named `augemnted-ocular-diseases.zip`, and the saved task2 results record `aod`. Do not replace it with ODIR merely because both contain fundus images.
3. **The source for `isic2024` has been confirmed by the project owner: the All ISIC data (20240629) Kaggle mirror.** Use the `tomooinubushi/all-isic-data-20240629` URL listed above. The local version has 33 classes, including `AIMP`, `acrochordon`, and `nevus`; annotations define the project's labels and splits.
4. **The public source version for ORAL remains unconfirmed.** The table links to a public release with the same name, but image-level correspondence between the renamed local files and the original release manifest has not been established.
5. **Download the source data, then apply the corresponding conversion and generate annotations.** Official splits, directory layouts, and label ordering may differ from the local project. Unconfirmed sources and derived data require additional provenance manifests for exact reproduction.

## 7. How the Code Locates the Data

- Local annotation directory: `/home/dataset2/czz_data/med_CL/JSON/`.
- Annotation filename per task: `<dataset_name>_annotation.json`, containing `data.train`, `data.val`, and `data.test`. Records usually follow `[relative_image_path, label]`.
- Existing local image-root mappings are in `dataset_dict` in `../Biomed_CLIP_group/dataset/json_dataloader.py`.
- Original conversion scripts are typically named `try.py` under the corresponding dataset roots. **Not all of these scripts are included in the PRIMED code directory.**
- PRIMED uses `--json_dir`, `--RAG_dir`, and `--dataset_roots` for annotations, references, and image roots, and `--model_config` / `--model_weights` for the model. Missing configuration raises explicit errors; see `README.md` for usage.
- Listing all tasks does not mean that the current PRIMED code can run all 18 tasks without additional configuration. Extended tasks also require their path mappings and class prompts.

### Local Evidence Supporting This List

- Main experiment tasks: `../Biomed_CLIP_group/run_paper_main_experiments.bash`.
- Training and reference-data loading: `../Biomed_CLIP_group/main.py` and `../Biomed_CLIP_group/model/`.
- Recorded training task names: result matrices under `../Biomed_CLIP_group/result/`; extended tasks are in `result/rebuttal/`.
- Explicit mirror provenance: local `.hfd/repo_metadata.json` files for EyePACS, BMC, and PitVis, and the local NCT download script.
- Image/label counts: current annotations under `/home/dataset2/czz_data/med_CL/JSON/`, rather than official release counts from websites.

> This document records dataset names, access URLs, and version relationships. It does not claim that all public packages have been downloaded and does not replace each dataset's license, citation requirements, or original release documentation.
