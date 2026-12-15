# PRIMED 数据集网址记录

整理日期：**2026-12-15**。

本文件集中记录 PRIMED **15 个主实验数据集的发布 / 下载网址**（第 1、2 节），并保留已有的扩展实验、参考数据和本地处理说明。任务范围依据 `Biomed_CLIP_group` 的启动脚本及现存训练结果，不将数据目录中的所有文件都算作训练数据。

- **主实验：15 个数据集**，即 HieraMedTransfer 的 9 个任务和 MedXtreme 的 6 个任务。
- **扩展实验：3 个数据集**，即 Br35H、ORAL、SARS-COV-2；现存 rebuttal 结果矩阵中有这些训练任务。
- **参考 / 回放数据**另外列出：医学 RAG 图文库、固定医学参考集、自然图像参考文本、GIFT 合成数据和 iCaRL exemplars。
- **不列入已使用任务：** `odir5k`、`aod+odir5k`。它们有加载支持，但当前保存的训练结果中没有对应任务。
- 本文件覆盖本项目可追溯的微调和参考数据，**不包括所加载基础模型的全部历史预训练语料**。

> **公开下载不等于可无限制使用。** 部分数据要求登录、申请访问或接受研究用途协议，不能统称为无需授权的“开源数据”。以下优先提供发布方、作者仓库或明确标记的镜像入口；未批量下载完整数据包，实际访问与使用条件以来源页面为准。
>
> **公开原始数据不等于本地处理版本。** 本地重命名、抽帧、标签映射及 JSON 划分不会随原始数据自动提供。名称有歧义或来源版本尚未确认的项目已显式标注，不将候选链接写成已经证明完全一致的来源。

## 已确认的 ISIC 数据来源

- **项目任务名：** `isic2024`
- **实际使用的数据来源：** Kaggle 镜像 **All ISIC data (20240629)**，发布者 `tomooinubushi`。
- **数据网址：** <https://www.kaggle.com/datasets/tomooinubushi/all-isic-data-20240629>
- **确认依据：** 用户于 **2026-12-15** 确认此前列出的“候选镜像”就是实际使用的来源，因此本文不再将其标为待确认来源。
- **版本区分：** 不要将上述镜像与 ISIC 2024 官方竞赛包混为一谈；本地使用的是项目处理后的 33 类数据和 JSON 划分。来源确认不代表已完成公开包与本地数据的逐图校验。

## 1. 主实验一：HieraMedTransfer（9 个数据集）

| 代码中的任务名 | 实际数据集 / 本地使用内容 | 公开下载入口 | 获取与版本说明 |
|---|---|---|---|
| `ranzcr` | RANZCR CLiP：胸部 X-ray 导管 / 管线位置，11 个多标签输出 | [Kaggle 官方竞赛数据](https://www.kaggle.com/competitions/ranzcr-clip-catheter-line-classification/data) | 登录并接受竞赛规则后获取图像及 `train.csv`；提交模板不是真实标注。 |
| `chexchonet` | CheXchoNet：具有超声心动图相关标注的胸部 X-ray；本地按 `slvh`、`dlv` 组合为 4 类 | [PhysioNet 官方数据集 v1.0.0](https://physionet.org/content/chexchonet/1.0.0/) | **受控访问**；按 PhysioNet 页面完成账号认证和数据使用协议，不能保证匿名直接下载。 |
| `pd` | COVID19, pneumonia and normal chest X-ray PA dataset；本地为 COVID / normal / pneumonia 三分类 | [Mendeley Data 原始发布 v1](https://data.mendeley.com/datasets/jctsfj2sfn/1) | 下载该发布页中的数据；本地来源文件夹为 `COVID19_Pneumonia_Normal_Chest_Xray_PA_Dataset`，不是单独的二分类 Chest X-Ray Pneumonia 数据集。 |
| `breakhis` | BreaKHis：乳腺组织病理；本地合并为 benign / malignant 两类 | [UFPR 官方发布与下载页](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) | 使用 BreaKHis 图像包；保留病例编号和放大倍数信息。 |
| `chaoyang` | Chaoyang：结直肠组织病理图像，4 类 | [作者数据发布页](https://bupt-ai-cz.github.io/HSA-NRL/) · [作者 GitHub / 数据说明](https://github.com/bupt-ai-cz/HSA-NRL) | 从作者页面的下载入口获取；作者仓库列有非商业使用及再分发限制。 |
| `nucls` | **实际为 GasHisSDB 的 160×160 子集**，Normal / Abnormal 两类 | [GasHisSDB 作者 Figshare 发布页](https://figshare.com/articles/dataset/GasHisSDB/15066147) | **不要按任务名下载 NuCLS 来替代。** 本地转换脚本明确读取 `NuCLS/GasHisSDB/160`；公开包还包含其他尺寸子集。 |
| `eyepacs` | EyePACS 糖尿病视网膜病变，5 类；本地使用 resized 版本 | [与本地缓存对应的 Hugging Face 打包版](https://huggingface.co/datasets/bumbledeep/eyepacs) · [上游 resized 数据](https://www.kaggle.com/datasets/tanlikesmath/diabetic-retinopathy-resized) · [原始竞赛](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/data) | 优先使用 `bumbledeep/eyepacs` 复现当前输入；本地缓存明确记录了这个仓库 ID。它不等同于直接使用原始全分辨率竞赛包。 |
| `airogs` | Rotterdam EyePACS AIROGS：眼底青光眼筛查；本地 NRG / RG 两类 | [官方挑战说明](https://airogs.grand-challenge.org/data-and-challenge/) · [Zenodo 数据记录](https://zenodo.org/records/5793241) | Zenodo 数据记录为**受限文件访问**，须按页面申请；本地按公开训练部分整理为 train / val / test。 |
| `farfum-rop` | FARFUM-RoP：早产儿视网膜病变；本地 normal / pre_plus / plus 三类 | [作者 Figshare 数据集合](https://figshare.com/collections/FARFUM-RoP/6721269) · [原始数据论文 / Data availability](https://www.nature.com/articles/s41597-024-03897-7) | 获取各患者图像包及标签文件；本地原始材料包括 `patient01`–`patient68`、`Dataset_Labels.xlsx`。 |

## 2. 主实验二：MedXtreme（6 个数据集）

| 代码中的任务名 | 实际数据集 / 本地使用内容 | 公开下载入口 | 获取与版本说明 |
|---|---|---|---|
| `aod` | Augemnted Ocular Diseases / Augmented Ocular Diseases，8 类眼底图像 | [数据发布者 Kaggle 页面](https://www.kaggle.com/datasets/nurmukhammed7/augemnted-ocular-diseases) | URL 的 `augemnted` 是发布页本身的拼写；本地原始压缩包同名。这里是 **AOD**，不是 `odir5k` 或 `aod+odir5k`。 |
| `bmc` | Bone Marrow Cell Classification / Bone-Marrow-Cytomorphology_MLL，21 类 | [TCIA 原始数据集合](https://www.cancerimagingarchive.net/collection/bone-marrow-cytomorphology_mll/) · [原始数据 DOI](https://doi.org/10.7937/TCIA.AXH3-T579) · [与本地缓存对应的 HF 打包版](https://huggingface.co/datasets/ekim15/bone_marrow_cell_dataset) | 本地转换脚本读取 HF parquet 格式；缓存明确记录 `ekim15/bone_marrow_cell_dataset`。原始 TCIA 数据与镜像的打包方式、划分可能不同。 |
| `isic2024` | All ISIC data (20240629)；本地为 33 类 ISIC 皮肤图像版本，81,722 条记录 | [实际使用的 Kaggle 镜像：All ISIC data (20240629)](https://www.kaggle.com/datasets/tomooinubushi/all-isic-data-20240629) | **用户已确认使用该镜像。** 以此链接作为项目数据来源入口；训练 / 验证 / 测试划分仍以本地 JSON 为准，不用同名的 ISIC 2024 官方竞赛包替代。 |
| `nctcrche100k` | NCT-CRC-HE-100K：结直肠病理组织块，9 类 | [作者 Zenodo 原始发布](https://zenodo.org/records/1214456) · [与本地下载脚本对应的 HF 镜像](https://huggingface.co/datasets/DykeF/NCTCRCHE100K) | 当前转换脚本读取颜色标准化的 `NCT-CRC-HE-100K-png`；不要误用 `NONORM` 或单独的 `CRC-VAL-HE-7K` 代替这 100K 图像。 |
| `NIH-Chest-X-ray-dataset` | NIH ChestX-ray14 / ChestX-ray8；本地编码为 14 个疾病标签加 `No Finding`，共 15 个输出 | [Google Cloud 官方托管与下载说明](https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest) · [NIH 数据 Kaggle 发布页](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 获取图像及 `Data_Entry_2017.csv`；本地标签映射以 annotation 的 `class_names` 为准，不能把 15 个输出解释成 15 种疾病。 |
| `PITVIS` | PitVis-2023：垂体手术内镜视频与步骤标注；本地抽帧为 15 类 | [作者 HF 数据仓库 / 下载](https://huggingface.co/datasets/UCL-WEISS/PitVis-2023) · [作者 GitHub](https://github.com/dreets/pitvis) | 本地缓存明确记录该 HF 仓库。需要视频、步骤标注并按本地规则抽帧；作者数据卡列出 CC BY-NC-ND 4.0，使用前阅读完整条款。 |

## 3. 已记录的扩展实验（3 个数据集）

这三项出现在 `Biomed_CLIP_group/result/rebuttal/` 的训练结果中，**不是 PRIMED 默认 9 任务**。当前 PRIMED 的路径字典和任务文本也不完整支持这些扩展项，需要另行配置后才能运行。

| 代码中的任务名 | 数据集 / 本地使用内容 | 公开下载入口 | 获取与版本说明 |
|---|---|---|---|
| `Br35H` | Br35H: Brain Tumor Detection 2020；本地 no / yes 二分类 MRI | [作者 Kaggle 发布页](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) | 本地共 3,000 条记录，已重命名并重新划分；当前任务使用分类标签，不是肿瘤定位标注。 |
| `oral` | ORAL：Calculus、Data caries、Gingivitis、Mouth Ulcer、Tooth Discoloration、hypodontia 六分类 | [公开同名数据发布页 / 候选来源](https://www.kaggle.com/datasets/salman69sajid/oral-diseases) | **原始发布版本待确认。** 本地只有处理后图像、JSON 和标签说明；未保存足以逐图追溯该发布页版本的源清单，不能保证下载后立即得到本地相同样本。 |
| `SARS-COV-2` | SARS-CoV-2 CT-scan Dataset；COVID / non-COVID 二分类 CT | [数据发布者 Kaggle 页面](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset) | 本地使用重新命名和划分后的图像；以本地 JSON 标签说明核对类别顺序。 |

## 4. 本地标注规模

下表是 `/home/dataset2/czz_data/med_CL/JSON/*_annotation.json` 中的**记录条数**，仅用于确认当前项目使用的数据版本。它不是公开发布包的官方样本数，也不保证记录均对应唯一图像；下载原数据后不能直接假定会得到相同计数。

| 实验组 | 任务名 | train | val | test |
|---|---|---:|---:|---:|
| 主实验一 | `ranzcr` | 26,932 | 3,366 | 3,367 |
| 主实验一 | `chexchonet` | 57,271 | 7,159 | 7,159 |
| 主实验一 | `pd` | 3,660 | 456 | 459 |
| 主实验一 | `breakhis` | 6,327 | 790 | 791 |
| 主实验一 | `chaoyang` | 4,926 | 616 | 618 |
| 主实验一 | `nucls` | 26,627 | 3,328 | 3,329 |
| 主实验一 | `eyepacs` | 28,086 | 3,511 | 3,511 |
| 主实验一 | `airogs` | 81,153 | 10,144 | 10,145 |
| 主实验一 | `farfum-rop` | 1,226 | 153 | 154 |
| 主实验二 | `aod` | 11,847 | 1,477 | 1,489 |
| 主实验二 | `bmc` | 137,092 | 17,146 | 17,135 |
| 主实验二 | `isic2024` | 65,360 | 8,203 | 8,159 |
| 主实验二 | `nctcrche100k` | 79,994 | 10,002 | 10,004 |
| 主实验二 | `NIH-Chest-X-ray-dataset` | 89,696 | 11,212 | 11,212 |
| 主实验二 | `PITVIS` | 96,006 | 12,002 | 12,010 |
| 扩展实验 | `Br35H` | 2,400 | 300 | 300 |
| 扩展实验 | `oral` | 9,852 | 1,229 | 1,239 |
| 扩展实验 | `SARS-COV-2` | 1,984 | 247 | 250 |

## 5. 训练中的参考、检索及回放数据

下列数据不是额外的下游分类任务；是否参与损失取决于所选方法。**没有证据表明本地派生文件存在公开发布包时，不提供虚构的“一键下载链接”。**

| 数据 / 本地文件 | 用途 | 上游公开入口 | 复现当前项目还需要什么 |
|---|---|---|---|
| 本地 `open_pmc_18M/pmc_18M` 医学图文库，以及 `RAG/Embedding/17M_all.pt` | PRIMED 的医学检索候选库；本地文稿描述了 PubMed 文献采集、分图、caption 处理和嵌入构建 | [PubMed Central Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) · [PMC 批量获取说明](https://pmc.ncbi.nlm.nih.gov/tools/ftp/) · [BIOMEDICA 作者项目](https://biomedica.cs.stanford.edu/) | **本地约 18M 的处理版本 / 嵌入文件未找到可核实的公开下载链接。** 这些是上游来源与参考处理项目，不等于本地库；需要保留或发布项目自己的图像清单、处理脚本、caption 和索引版本。不要用公开 PMC-OA、PMC-15M 或 BIOMEDICA 的其他版本冒充完全相同的数据。 |
| `RAG/caption_csv/TOP100/` | PRIMED 按领域和已学任务选择的图文参考样本 | 上一行医学图文库的派生结果；检索入口为本项目 `RAG_find.py` | 需要检索语料、查询文本 `label_text.json`、检索 / 重排设置和每条 CSV 对应的 JSON；未发现独立公开发布包。 |
| `RAG/RAGmed_ref.csv` | 固定医学参考样本；由相关基线或统一参考变体使用 | 同上，PMC 医学图文库派生子集 | 当前 CSV 为 87,000 条记录；需要 CSV 中所引用的图像和 caption，单独拿到 CSV 不等于拿到图像数据。 |
| `RAG/normal_ref.csv`，其中路径形如 `cc_data/val/...` | 自然图像参考文本，ZSCL / SND 等实现使用；主入口加载它不代表所有方法都将其送入损失 | [Conceptual Captions 官方发布页](https://ai.google.com/research/ConceptualCaptions/) · [Google 作者项目](https://github.com/google-research-datasets/conceptual-captions) | 按加载器名称和路径判断为 Conceptual Captions 参考子集，**精确来源 / 版本仍须核对原始清单**。本地 CSV 为 5,910 条；原始网页图像可能失效。当前 PRIMED 核心实现主要使用 RAG 配对文本，而不是把这一子集当成新的分类任务。 |
| `RAG/caption_csv/t2i/gift.csv` | GIFT 基线使用的合成图像与文本 | 项目内 `../Biomed_CLIP_group/t2i.py` 生成，并由 `RAG/caption_csv/t2i/merge.py` 整理 | 当前 CSV 为 2,195 条记录。它是**生成数据而不是另一个公开真实图像数据集**；复现需保留提示词、生成模型、随机种子、生成参数和实际输出。 |
| `RAG/caption_csv/icarl/` | iCaRL 从已学任务训练集选择的 exemplars / 回放样本 | 本文件第 1–3 节中的对应训练数据；项目内 `../Biomed_CLIP_group/herd_get.py` | 不需要寻找额外的公开数据集；需要相同训练划分、特征模型和 exemplar 选择配置。 |

## 6. 使用前必须对齐的名称与版本

1. **`nucls` ≠ 当前目录里实际使用的 NuCLS 原始数据库。** 本地 `task1/patho/NuCLS/try.py` 的输入是 `GasHisSDB/160`，本清单据此提供 GasHisSDB 下载链接。
2. **`aod` ≠ `odir5k`。** AOD 的本地压缩包名为 `augemnted-ocular-diseases.zip`，现存 task2 结果也记录的是 `aod`；不要因为同属眼底数据就替换成 ODIR。
3. **`isic2024` 的来源已由用户确认：All ISIC data (20240629) Kaggle 镜像。** 使用本文给出的 `tomooinubushi/all-isic-data-20240629` 网址；本地有 33 个类，包含 `AIMP`、`acrochordon`、`nevus` 等，项目内标签与划分以 annotation 为准。
4. **ORAL 的公开来源版本尚未核实。** 表中提供同名公开下载入口，但本地重命名后的文件和原始发布清单尚未建立逐图对应关系。
5. **先下载，再执行对应转换并生成 annotation。** 原始包的官方划分、目录和标签顺序不一定与本地项目一致。对于本文未能确认的来源或派生数据，需要补充来源清单才能严格复现。

## 7. 当前代码如何找到这些数据

- 标注目录：`/home/dataset2/czz_data/med_CL/JSON/`。
- 每个任务的标注命名：`<dataset_name>_annotation.json`，包含 `data.train`、`data.val`、`data.test`；记录通常为 `[relative_image_path, label]`。
- 本地已配置的图像根目录：`../Biomed_CLIP_group/dataset/json_dataloader.py` 中的 `dataset_dict`。
- 原始数据转换脚本通常位于对应数据根目录的 `try.py`；这些脚本**不都包含在 PRIMED 代码目录内**。
- PRIMED 通过 `--json_dir`、`--RAG_dir` 和 `--dataset_roots` 指定本地标注、参考库及图像根目录；模型通过 `--model_config` / `--model_weights` 配置。未配置时明确报错，具体用法见 `FIXES.md`。
- 所有任务清单不表示 PRIMED 当前代码可以不经配置一次性运行全部 18 个任务；扩展任务还需要相应路径映射和类别文本。

### 纳入清单的本地证据

- 主实验任务：`../Biomed_CLIP_group/run_paper_main_experiments.bash`。
- 训练与参考数据加载：`../Biomed_CLIP_group/main.py`、`../Biomed_CLIP_group/model/`。
- 实际结果任务名：`../Biomed_CLIP_group/result/` 下的结果矩阵，扩展任务位于 `result/rebuttal/`。
- 明确的镜像来源：EyePACS、BMC、PitVis 本地 `.hfd/repo_metadata.json`；NCT 的本地下载脚本。
- 图像/标签规模：`/home/dataset2/czz_data/med_CL/JSON/` 中的当前 annotation，而不是网页中的原始发行规模。

> 本文件只整理数据名称、获取入口和版本关系，不表示已经下载所有公开包，也不替代各数据集自己的许可、引用要求和原始发布说明。
