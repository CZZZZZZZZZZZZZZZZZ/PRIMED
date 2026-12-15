"""Regression checks for class-to-prompt positions, not clinical validation."""

import pytest

from text_group import text_group


# Label order comes from the project's annotation class_names. Keep the label
# alongside its expected text so distinct concepts cannot silently be swapped.
EXPECTED_MAPPINGS = {
    'nctcrche100k': [
        ('ADI', 'This is a photo of adipose tissue.'),
        ('BACK', 'This is a photo of background.'),
        ('DEB', 'This is a photo of debris in colorectal tissue.'),
        ('LYM', 'This is a photo of lymphocytes.'),
        ('MUC', 'This is a photo of mucus.'),
        ('MUS', 'This is a photo of smooth muscle tissue.'),
        ('NORM', 'This is a photo of normal colon mucosa.'),
        ('STR', 'This is a photo of cancer-associated stroma.'),
        ('TUM', 'This is a photo of colorectal adenocarcinoma epithelium.'),
    ],
    'ranzcr': [
        ('ETT - Abnormal', 'This is a photo of an endotracheal tube placed incorrectly.'),
        ('ETT - Borderline', 'This is a photo of an endotracheal tube placed in a borderline abnormal position.'),
        ('ETT - Normal', 'This is a photo of a normally placed endotracheal tube.'),
        ('NGT - Abnormal', 'This is a photo of a nasogastric tube placed incorrectly.'),
        ('NGT - Borderline', 'This is a photo of a nasogastric tube placed in a borderline abnormal position.'),
        ('NGT - Incompletely Imaged', 'This is a photo of an incompletely imaged nasogastric tube.'),
        ('NGT - Normal', 'This is a photo of a normally placed nasogastric tube.'),
        ('CVC - Abnormal', 'This is a photo of a central venous catheter placed incorrectly.'),
        ('CVC - Borderline', 'This is a photo of a central venous catheter placed in a borderline abnormal position.'),
        ('CVC - Normal', 'This is a photo of a normally placed central venous catheter.'),
        ('Swan Ganz Catheter Present', 'This is a photo of the presence of a Swan Ganz catheter.'),
    ],
    'airogs': [
        ('NRG', 'This is a fundus image classified as non-referable glaucoma.'),
        ('RG', 'This is a fundus image classified as referable glaucoma.'),
    ],
}


@pytest.mark.parametrize(
    'dataset,index,label,expected',
    [(dataset, index, label, prompt)
     for dataset, mapping in EXPECTED_MAPPINGS.items()
     for index, (label, prompt) in enumerate(mapping)],
)
def test_verified_class_prompt_positions(dataset, index, label, expected):
    assert text_group[dataset][index] == expected, f'{dataset}[{index}] must describe {label}'


@pytest.mark.parametrize('dataset,count', [
    ('ranzcr', 11), ('chexchonet', 4), ('pd', 3), ('breakhis', 2),
    ('chaoyang', 4), ('nucls', 2), ('eyepacs', 5), ('airogs', 2),
    ('farfum-rop', 3), ('aod', 8), ('bmc', 21), ('isic2024', 33),
    ('nctcrche100k', 9), ('NIH-Chest-X-ray-dataset', 15), ('PITVIS', 15),
])
def test_main_task_prompt_counts(dataset, count):
    assert len(text_group[dataset]) == count
    assert all(isinstance(prompt, str) and prompt.strip() for prompt in text_group[dataset])
