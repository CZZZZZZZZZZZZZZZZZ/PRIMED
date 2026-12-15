import torch
from torchvision import transforms
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, RandomResizedCrop, InterpolationMode
import numpy as np
import random
import json
import re
from tqdm import tqdm
import os
import pandas as pd
import csv
from typing import List, Dict


RAG_ori_list = ['PET','Photoacoustic','Radionuclide Scan','SPECT','Thermal','Ultrasound imaging','X-ray','Electrocardiogram','Electroencephalogram','Endoscope','Fetal Endoscopy','Fluoroscopy','Laparoscopy','Micrograph','MRI','OCT','Panoramic Radiograph','Patho','Fundus','Hysteroscopy','Intraoral_Radiograph','Doppler_Ultrasound','Angiography','Audiogram','Cephalometric_Radiograph','Cone-beam_CT','Corneal_Topography','Coronary_Angiography','CT','Dermoscopy']

def create_collate_fn(tokenizer):
    """
    這是一個工廠函數，它接收 tokenizer 並返回一個配置好的 collate_fn。
    """
    def collate_fn(batch):
        """
        接收一批 (image, raw_text) 數據，進行整理。
        """
        # 1. 過濾掉無效樣本 (如果需要)
        # 在這個設計中，除非圖片路徑錯誤，否則不太可能為 None
        batch = [b for b in batch if b[0] is not None]
        if not batch:
            # 返回空的批次，或者根據需要處理
            return torch.tensor([]), torch.tensor([])

        # 2. 分離圖像和原始文本
        images, raw_texts = zip(*batch)

        # 3. 堆疊圖像
        images = torch.stack(images, dim=0)

        # 4. 使用 tokenizer 對整個批次的文本進行分詞、填充和轉換
        # tokenizer 接收一個字符串列表，會自動處理所有事情！
        # 這適用於 open_clip 和 Hugging Face 的 tokenizer
        texts = tokenizer(list(raw_texts))

        # 5. 返回結果
        return images, texts

    return collate_fn









#单标签处理
def single_collate_fn(batch):
    """
    自定义的collate函数，用于过滤掉无法加载的图像样本。
    """
    # 过滤掉值为None的条目
    batch = list(filter(lambda x: x[0] is not None, batch))
    if not batch:
        return torch.tensor([]), torch.tensor([])
    return torch.utils.data.dataloader.default_collate(batch)

# 多标签处理【RANZCR & ODIR-5K】
# 定义统一的图像预处理
preprocess = transforms.Compose([
    transforms.Resize((336, 336)),  # CLIP 默认输入尺寸
    transforms.ToTensor(),           # 转成 [C,H,W] 张量
])

def multi_collate_fn(batch):
    """
    自定义collate函数，处理图像和多标签。
    过滤掉图像为空的条目，保证每个labels是list。
    """
    # 过滤掉图像为None的样本
    batch = [b for b in batch if b[0] is not None]
    if not batch:
        return torch.tensor([]), []

    # 分离图像和标签
    images, labels = zip(*batch)

    # stack图像
    images = torch.stack(images, dim=0)

    # labels保持为list of lists（多标签）
    labels = list(labels)

    return images, labels


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _convert_to_rgb(image):
    return image.convert('RGB')

def _transform(n_px: int, is_train: bool):
    normalize = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    if is_train:
        return Compose([
            RandomResizedCrop(n_px, scale=(0.9, 1.0), interpolation=InterpolationMode.BICUBIC),
            _convert_to_rgb,
            ToTensor(),
            normalize,
        ])
    else:
        return Compose([
            Resize(n_px, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(n_px),
            _convert_to_rgb,
            ToTensor(),
            normalize,
        ])



def assign_learning_rate(param_group, new_lr):
    param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length

def cosine_lr(optimizer, base_lrs, warmup_length, steps):
    if steps <= 0 or warmup_length < 0:
        raise ValueError("steps must be positive and warmup_length nonnegative.")
    if not isinstance(base_lrs, list):
        base_lrs = [base_lrs for _ in optimizer.param_groups]
    assert len(base_lrs) == len(optimizer.param_groups)

    def _lr_adjuster(step):
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            if step < warmup_length:
                lr = _warmup_lr(base_lr, warmup_length, step)
            else:
                e = step - warmup_length
                es = steps - warmup_length
                lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
            assign_learning_rate(param_group, lr)

    return _lr_adjuster



def sample_tensor_rows(ref_texts: torch.Tensor, num_to_sample: int) -> torch.Tensor:
    """
    从输入的张量中随机抽取指定数量的行。

    这个函数会生成一个随机的索引排列，并用它来从原始张量中
    选取一个子集，从而实现无放回的随机抽样。

    Args:
        ref_texts (torch.Tensor): 源张量，将从这个张量中抽取行。
        num_to_sample (int): 需要抽取的行的数量。

    Returns:
        torch.Tensor: 一个新的张量，包含了从源张量中随机抽取的行。

    Raises:
        ValueError: 如果 num_to_sample 大于张量中的总行数，则会引发此异常。
    """
    # 获取源张量的总行数
    total_samples = ref_texts.shape[0]

    # 检查请求的样本数量是否有效
    if num_to_sample > total_samples:
        raise ValueError(
            f"请求的样本数量 ({num_to_sample}) 大于张量中的总行数 ({total_samples})。"
        )

    # 为了避免不必要的数据传输，直接在张量所在的设备上生成索引
    indices = torch.randperm(total_samples, device=ref_texts.device)

    # 从随机排列的索引中，取出前 num_to_sample 个
    selected_indices = indices[:num_to_sample]

    # 使用这些随机索引来从原始张量中选取行，得到新的张量
    sampled_tensor = ref_texts[selected_indices]

    return sampled_tensor

def generate_task_list(root_dir: str, categories: list[str], mode: str, k: int, **kwargs) -> list[dict]:
    """
    一个多功能的“任务清单”生成函数。

    此函数负责执行所有复杂的采样逻辑，并返回一个元数据列表（即“任务清单”）。
    这个列表随后可以被一个简单标准的PyTorch Dataset用来进行高效的多进程数据加载。
    它首先会在内存中构建一个关于所有可用数据的快速索引，然后根据指定的模式进行采样。

    Args:
        root_dir (str): 数据集的根目录，例如 './caption_csv/TOP100/'。
        categories (list[str]): 希望从中采样的类别列表，例如 ['CT', 'MRI']。
        mode (str): 指定采样模式。可选项为:
                      'random_m': 从所有指定类别中随机挑选 M 个标题。
                      'all_for_category': 获取在 `categories` 列表中所有指定类别下的全部标题。
        k (int): 为每个选中的标题提取排名前 K 的图片。

    Keyword Args (**kwargs):
        m (int): 当 mode='random_m' 时必须提供，指定要随机挑选的标题数量。

    Returns:
        list[dict]: 一个元数据字典的列表。每个字典代表一个待加载的图片，
                    包含了图片路径和所有相关的上下文信息，但不包含图片本身。

    Raises:
        ValueError: 如果传入的参数不合法（例如，模式错误、缺少必要的关键字参数等）。
        RuntimeError: 如果根据提供的路径和类别无法构建任何数据索引。
    """

    # --- 内部函数：构建数据索引 ---
    # 这个函数的作用是预先加载所有需要的元数据到内存中，避免在后续处理中频繁读写磁盘，从而提高效率。
    def _build_index(base_dir, cat_list):
        print("开始构建内存数据索引...")
        # data_map 用于存储按类别组织的元数据：{类别: {标题索引: {caption: ..., df: ...}}}
        data_map = {category: {} for category in cat_list}
        # caption_pool 用于 'random_m' 模式，汇集所有类别的 (类别, 标题索引) 对以供随机抽样。
        caption_pool = []
        for category in cat_list:
            category_path = os.path.join(base_dir, category)
            if not os.path.isdir(category_path):
                print(f"警告: 找不到类别目录 '{category_path}'，已跳过。")
                continue

            csv_files = [f for f in os.listdir(category_path) if re.match(r'^\d+\.csv$', f)]
            for csv_file in tqdm(csv_files, desc=f"索引类别 '{category}'"):
                try:
                    caption_index = int(os.path.splitext(csv_file)[0])
                    json_path = os.path.join(category_path, f"{caption_index}.json")
                    if not os.path.exists(json_path):
                        continue

                    # 读取与csv文件对应的json文件，获取查询标题(query caption)
                    with open(json_path, 'r', encoding='utf-8') as f:
                        query_caption = list(json.load(f).values())[0]

                    # 读取csv文件，它包含了与查询标题相关的图片信息
                    df = pd.read_csv(os.path.join(category_path, csv_file))

                    # 将标题和图片信息存入 data_map
                    data_map[category][caption_index] = {"caption": query_caption, "df": df}
                    caption_pool.append((category, caption_index))
                except Exception as e:
                    tqdm.write(f"处理文件 {csv_file} 时发生错误: {e}")

        print(f"数据索引构建完成！共找到 {len(caption_pool)} 个有效标题。")
        return data_map, caption_pool

    # --- 主函数逻辑 ---

    # 如果输入的 categories 列表为空，直接返回 None，避免后续操作出错。
    if not categories:
        print("警告：输入的 'categories' 列表为空，直接返回 None。")
        return None

    # 1. 构建索引
    data_map, caption_pool = _build_index(root_dir, categories)
    if not caption_pool:
        raise RuntimeError("未能从指定路径构建任何数据索引，请检查路径和文件结构。")

    # 2. 根据模式选择要处理的标题
    selected_captions = []
    if mode == 'random_m':
        m = kwargs.get('m')
        if m is None:
            raise ValueError("当 mode='random_m' 时，必须提供关键字参数 'm'。")
        if m > len(caption_pool):
             raise ValueError(f"请求随机抽样的标题数 M ({m}) 大于标题池中的总数 ({len(caption_pool)})。")
        print(f"模式 'random_m': 将从 {len(caption_pool)} 个标题中随机选择 {m} 个。")
        # 从所有标题池中无放回地随机抽取 m 个
        selected_captions = random.sample(caption_pool, m)

    # ==================== 代码修改区域 START ====================
    elif mode == 'all_for_category':
        # 【已修改】不再需要从 kwargs 获取单个 'category' 参数。
        # 【已修改】直接使用传入的 'categories' 列表来处理多个数据集。
        print(f"模式 'all_for_category': 将选择提供的 {len(categories)} 个类别下的所有标题: {categories}")

        # 遍历 'categories' 列表中的每一个类别名称
        for category_name in categories:
            # 检查这个类别是否在成功构建的索引中（可能某个类别的目录不存在或为空）
            if category_name in data_map:
                # 将该类别下的所有标题索引（caption_idx）添加到待处理列表 selected_captions 中
                for caption_idx in data_map[category_name].keys():
                    selected_captions.append((category_name, caption_idx))
    # ==================== 代码修改区域 END ====================
    else:
        raise ValueError(f"未知的模式: '{mode}'。可用模式为 'random_m', 'all_for_category'。")

    # 3. 生成元数据任务清单
    print(f"正在为选中的 {len(selected_captions)} 个标题生成 Top-{k} 图片的任务清单...")
    task_list = []
    # 遍历上一步选出的所有标题
    for category, caption_index in tqdm(selected_captions, desc="生成元数据"):
        caption_data = data_map[category][caption_index]
        # 从 DataFrame 中安全地截取前 k 行，即使总行数小于 k 也不会报错
        df = caption_data["df"].head(k)
        # 遍历这 k 张图片的信息
        for _, row in df.iterrows():
            # 为每张图片创建一个包含所有相关信息的字典
            task_list.append({
                "image_path": row['image_path'],
                "rank": row['rank'],
                "query_caption": caption_data["caption"],
                "original_caption": row['caption'],
                "category": category,
                "clip_score": row.get('clip_similarity_score', None),
                "text_sim_score": row.get('text_similarity_score', None)
            })

    print("任务清单生成完毕！")
    return task_list

DATASET_TO_ELEMENT_MAP = {
    "ranzcr": "X-ray",
    "chexchonet": "X-ray",
    "pd": "X-ray",
    "NIH-Chest-X-ray-dataset": "X-ray",
    "nctcrche100k": "Patho",
    "breakhis": "Patho",
    "chaoyang": "Patho",
    "nucls": "Patho",
    "eyepacs": "Fundus",
    "airogs": "Fundus",
    "farfum-rop": "Fundus",
    "aod": "Fundus",
    "bmc": "Micrograph",
    "PITVIS": "Endoscope",
    "isic2024": "Dermoscopy",
}

def move_element(dataset_name: str, list1: list, list2: list):
    """
    根据给定的数据集名称，将特定元素从 list1 移动到 list2。

    这个函数会执行以下操作：
    1. 使用全局映射 DATASET_TO_ELEMENT_MAP 查找与 dataset_name 对应的元素。
    2. 如果在 list1 中找到该元素，则从 list1 中删除它。
    3. 如果在 list1 中未找到该元素，则不操作 list1。
    4. 无论 list1 中是否存在该元素，都将其添加到 list2 中。
    5. 如果 dataset_name 在全局映射中不存在，则函数不执行任何操作并打印警告。

    Args:
        dataset_name (str): 数据集的名称，用于在全局映射中查找对应的元素。
        list1 (list): 源列表，将从中删除元素。
        list2 (list): 目标列表，将向其添加元素。
    """
    # 1. 从全局 map 中获取要操作的元素名
    element_to_move = DATASET_TO_ELEMENT_MAP.get(dataset_name)

    # 如果数据集名称无效（在map中找不到），则打印警告并直接返回
    if element_to_move is None:
        print(f"警告: 数据集名称 '{dataset_name}' 在全局映射中未定义，操作已跳过。")
        return

    # 2. 检查元素是否存在于 list1 中
    if element_to_move in list1:
        # 3. 若存在，则从 list1 中删除
        list1.remove(element_to_move)
        print(f"元素 '{element_to_move}' 已从 list1 中删除。")
    else:
        # 若不存在，则不进行任何操作
        print(f"元素 '{element_to_move}' 在 list1 中不存在，无需删除。")

    # 4. 将该元素增加到 list2
    # 为了避免重复添加，可以先检查一下（可选）
    if element_to_move not in list2:
        list2.append(element_to_move)
        print(f"元素 '{element_to_move}' 已增加到 list2。")
    else:
        print(f"元素 '{element_to_move}' 已存在于 list2，无需重复增加。")


def extract_labels_from_json(json_path, split='train'):
    """
    【修正版】快速從特定結構的 JSON 文件中抽取出所有標籤列表。
    """
    print(f"正在從 {json_path} (split: {split}) 快速提取標籤...")
    labels = []
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 根據您的 JSON 結構，需要先進入 'data'，再進入對應的 split
    if 'data' not in data or split not in data['data']:
        raise ValueError(f"在 JSON 文件中找不到 'data' -> '{split}' 路徑")

    # 現在 data_list纔是我們想要遍歷的列表，例如 [["path1.jpg", 0], ...]
    data_list = data['data'][split]

    for item in tqdm(data_list, desc="快速掃描標籤"):
        # 每個 item 是一個列表，例如 ["image_name_1.jpg", 0]
        # 標籤是第二個元素，索引為 1
        label = item[1]  # <--- 關鍵修正！
        labels.append(label)

    return labels



def gift_topk(csv_path: str, valid_categories: list, num_samples: int) -> list[dict]:
    """
    從 CSV 文件中讀取數據，按類別篩選，並隨機抽樣生成元數據列表。

    Args:
        csv_path (str): CSV 文件的路徑。
        valid_categories (list): 一個包含所有有效 'category' 名稱的列表。
        num_samples (int): 需要隨機抽取的樣本數量。

    Returns:
        list[dict]: 一個包含抽樣結果的元數據列表。
                    每個元素都是一個 {'image_path': str, 'text': str} 格式的字典。
    """
    print("開始處理 CSV 文件...")

    # 為了更快的查找，將列表轉換為集合 (Set)
    valid_categories_set = set(valid_categories)

    filtered_data = []
    try:
        with open(csv_path, mode='r', encoding='utf-8', newline='') as f:
            # 使用 DictReader 可以方便地通過列名訪問數據
            reader = csv.DictReader(f)
            for row in reader:
                # 檢查 'category' 是否在我們有效的類別集合中
                if row.get('category') in valid_categories_set:
                    # 如果符合條件，只提取需要的'image_path'和'text'
                    filtered_data.append({
                        'image_path': row['image_path'],
                        'text': row['text']
                    })
    except FileNotFoundError:
        print(f"錯誤: 找不到 CSV 文件: {csv_path}")
        return []
    except Exception as e:
        print(f"讀取或處理 CSV 文件時發生錯誤: {e}")
        return []

    print(f"篩選完成！共找到 {len(filtered_data)} 筆符合條件的數據。")

    # 檢查是否有足夠的數據可供抽樣
    num_available = len(filtered_data)
    if num_available == 0:
        print("警告: 沒有找到任何符合條件的數據，返回空列表。")
        return []

    if num_available < num_samples:
        print(f"警告: 符合條件的數據只有 {num_available} 筆，少于要求的 {num_samples} 筆。")
        print("將返回所有可用的數據（順序已打亂）。")
        random.shuffle(filtered_data) # 打亂順序
        return filtered_data

    # 從篩選後的數據中隨機抽取指定數量的樣本
    print(f"正在從中隨機抽取 {num_samples} 筆數據...")
    metadata_list = random.sample(filtered_data, num_samples)

    print("元數據列表創建成功！")
    return metadata_list


def extract_exemplars_only(root_dir: str, learned_dataset_list: List[str], memory_bank_size: int) -> List[Dict[str, str]]:
    """
    一个专用的工具函数，仅用于从已学习的任务中提取范例数据 (Exemplars)。

    它会根据指定的总内存大小，平均分配给每个已学习的任务，并从每个任务对应
    的CSV文件顶部提取相应数量的样本。

    【新功能】：在提取完成后，会打印一个清晰的摘要，说明每个数据集的来源和数量。

    Args:
        root_dir (str): 存放所有CSV文件的根目录。
        learned_dataset_list (List[str]): 一个包含【已经学习过】的数据集名字的列表。
        memory_bank_size (int): 用于存储旧任务范例的总内存大小（样本数量）。

    Returns:
        List[Dict[str, str]]: 一个仅包含所有旧任务范例数据的字典列表。
                               如果 `learned_dataset_list` 为空或 memory_bank_size <= 0，
                               则返回一个空列表。
    """
    print("--- 开始仅提取旧任务的范例数据 (Exemplars) ---")

    if not learned_dataset_list or memory_bank_size <= 0:
        print("已学习任务列表为空或内存大小为0，返回空列表。")
        return []

    exemplars_list = []
    # 新增：用于存储每个数据集提取数量的字典
    summary_stats = {}

    exemplars_per_task = memory_bank_size // len(learned_dataset_list)

    if exemplars_per_task == 0:
        print(f"警告: memory_bank_size ({memory_bank_size}) 太小，无法为每个已学习的任务分配至少一个范例。将返回空列表。")
        return []

    print(f"总内存大小: {memory_bank_size}，已学习任务数量: {len(learned_dataset_list)}。")
    print(f"将从每个旧任务中提取 {exemplars_per_task} 个范例...")

    for task_name in learned_dataset_list:
        csv_path = os.path.join(root_dir, f"{task_name}.csv")
        try:
            df = pd.read_csv(csv_path, header=None, names=['image_path', 'text', 'category'])
            exemplars_df = df.head(exemplars_per_task)

            # 记录实际提取的数量
            actual_count = len(exemplars_df)
            summary_stats[task_name] = actual_count

            exemplars_list.extend(exemplars_df.to_dict('records'))
            print(f"  - 已从 '{task_name}' 成功提取 {actual_count} 个范例。")

        except FileNotFoundError:
            print(f"警告: 找不到已学习任务 '{task_name}' 的CSV文件，路径: {csv_path}。已跳过。")
            # 即使文件找不到，也记录为0
            summary_stats[task_name] = 0
        except Exception as e:
            print(f"读取 '{csv_path}' 时发生错误: {e}")
            summary_stats[task_name] = 0

    print(f"--- 提取完成 ---")

    # ======================================================
    # 新增的摘要打印部分
    # ======================================================
    print("\n--- 数据来源摘要 ---")
    if not summary_stats:
        print("未从任何数据集中提取数据。")
    else:
        for task_name, count in summary_stats.items():
            print(f" - 数据集: '{task_name}', 提取数量: {count} 条")
    print("--------------------")
    # ======================================================

    print(f"总计成功提取 {len(exemplars_list)} 条范例数据。")

    return exemplars_list
