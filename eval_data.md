# PRIMED Dataset URLs


This document records the **release and download URLs for the 15 main PRIMED datasets** in Sections 1 and 2, and retains information about extended experiments, reference data, and local preprocessing. The task list is based on the launch scripts and saved training results in `Biomed_CLIP_group`, rather than treating every file in the data directories as training data.

- **Main experiments: 15 datasets**, comprising nine HieraMedTransfer tasks and six MedXtreme tasks.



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




