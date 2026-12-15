text_group = {
    # task1-eye
    'eyepacs': [
        "This is a photo of no diabetic retinopathy.",
        "This is a photo of mild retinopathy.",
        "This is a photo of moderate retinopathy.",
        "This is a photo of severe retinopathy.",
        "This is a photo of proliferative retinopathy."
    ],

    # AIROGS class order: NRG (non-referable), RG (referable).
    'airogs':[
        "This is a fundus image classified as non-referable glaucoma.",
        "This is a fundus image classified as referable glaucoma."
    ],

    # ROP-Retinopathy of prematurity
    'farfum-rop':[
        "This is a photo of normal Retinopathy of prematurity.",
        "This is a photo of pre_plus Retinopathy of prematurity.",
        "This is a photo of plus Retinopathy of prematurity."
    ],


    # task1-patho
    # Breast tissue sections乳腺组织切片良性/恶性
    'breakhis':[
        "This is a photo of benign Breast tissue sections.",
        "This is a photo of malignant Breast tissue sections."
    ],

    'chaoyang':[
        "This is a photo of normal colon mucosa.",
        "This is a photo of serrated lesion in the colon.",
        "This is a photo of adenocarcinoma in the colon.",
        "This is a photo of adenoma in the colon."
    ],

    'nucls':[
        "This is a photo of a normal stomach tissue.",
        "This is a photo of an abnormal stomach tissue."
    ],


    # task1-patho
    'chexchonet':[
        "This is a photo of a patient with normal left ventricle.",
        "This is a photo of a patient with dilated left ventricle.",
        "This is a photo of a patient with severe left ventricular hypertrophy.",
        "This is a photo of a patient with severe left ventricular hypertrophy and dilated left ventricle."
    ],

    'pd': [
        "This is a photo of covid X-ray.",
        "This is a photo of normal X-ray.",
        "This is a photo of pneumonia X-ray.",
    ],

    # Keep annotation order; NGT indices 5 and 6 mean incompletely imaged and normal.
    'ranzcr':[
        "This is a photo of an endotracheal tube placed incorrectly.",
        "This is a photo of an endotracheal tube placed in a borderline abnormal position.",
        "This is a photo of a normally placed endotracheal tube.",
        "This is a photo of a nasogastric tube placed incorrectly.",
        "This is a photo of a nasogastric tube placed in a borderline abnormal position.",
        "This is a photo of an incompletely imaged nasogastric tube.",
        "This is a photo of a normally placed nasogastric tube.",
        "This is a photo of a central venous catheter placed incorrectly.",
        "This is a photo of a central venous catheter placed in a borderline abnormal position.",
        "This is a photo of a normally placed central venous catheter.",
        "This is a photo of the presence of a Swan Ganz catheter."
    ],

    # task2
    'bmc':[
        "This is a photo of an abnormal eosinophil.",
        "This is a photo of an artefact .",
        "This is a photo of a basophil.",
        "This is a photo of a blast cell.",
        "This is a photo of an erythroblast.",
        "This is a photo of an eosinophil.",
        "This is a photo of a faggot cell.",
        "This is a photo of a hairy cell.",
        "This is a photo of a smudge cell.",
        "This is a photo of an immature lymphocyte.",
        "This is a photo of a lymphocyte.",
        "This is a photo of a metamyelocyte.",
        "This is a photo of a monocyte.",
        "This is a photo of a myelocyte.",
        "This is a photo of a band neutrophil.",
        "This is a photo of a segmented neutrophil.",
        "This is a photo of a non-identifiable cell.",
        "This is a photo of another type of bone marrow cell.",
        "This is a photo of a proerythroblast.",
        "This is a photo of a plasma cell.",
        "This is a photo of a promyelocyte."
    ],



    'PITVIS':[
        "This is a photo of anterior sphenoidotomy.",
        "This is a photo of debris clearance.",
        "This is a photo of dural sealant application.",
        "This is a photo of durotomy.",
        "This is a photo of fat graft placement.",
        "This is a photo of gasket seal construction.",
        "This is a photo of haemostasis.",
        "This is a photo of nasal corridor creation.",
        "This is a photo of nasal packing.",
        "This is a photo of other.",
        "This is a photo of sellotomy.",
        "This is a photo of septum displacement.",
        "This is a photo of sphenoid sinus clearance.",
        "This is a photo of synthetic graft placement.",
        "This is a photo of tumour excision."

    ],

    'aod':[
        "This is a photo of age-related macular degeneration.",
        "This is a photo of cataract.",
        "This is a photo of diabetic retinopathy.",
        "This is a photo of glaucoma.",
        "This is a photo of hypertensive retinopathy.",
        "This is a photo of myopia.",
        "This is a photo of a healthy retina.",
        "This is a photo of other retinal conditions."
    ],

    'odir5k':[
        "This is a photo of age-related macular degeneration.",
        "This is a photo of cataract.",
        "This is a photo of diabetes-related retinal changes.",
        "This is a photo of glaucoma.",
        "This is a photo of hypertensive retinopathy.",
        "This is a photo of pathological myopia.",
        "This is a photo of a healthy retina.",
        "This is a photo of other ocular diseases or abnormalities."
    ],

    'aod+odir5k':[
        "This is a photo of age-related macular degeneration.",
        "This is a photo of cataract.",
        "This is a photo of diabetes-related retinal changes.",
        "This is a photo of glaucoma.",
        "This is a photo of hypertensive retinopathy.",
        "This is a photo of pathological myopia.",
        "This is a photo of a healthy retina.",
        "This is a photo of other ocular diseases or abnormalities."
    ],

    # NCT class order: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM.
    'nctcrche100k':[
        "This is a photo of adipose tissue.",
        "This is a photo of background.",
        "This is a photo of debris in colorectal tissue.",
        "This is a photo of lymphocytes.",
        "This is a photo of mucus.",
        "This is a photo of smooth muscle tissue.",
        "This is a photo of normal colon mucosa.",
        "This is a photo of cancer-associated stroma.",
        "This is a photo of colorectal adenocarcinoma epithelium."
    ],

    'isic2024':[
        "This is a photo of an atypical melanocytic lesion called AIMP.",
        "This is a photo of a skin tag.",
        "This is a photo of actinic keratosis.",
        "This is a photo of angiofibroma or fibrous papule.",
        "This is a photo of angiokeratoma.",
        "This is a photo of angioma.",
        "This is a photo of atypical melanocytic proliferation.",
        "This is a photo of atypical spitz tumor.",
        "This is a photo of basal cell carcinoma.",
        "This is a photo of cafe-au-lait macule.",
        "This is a photo of clear cell acanthoma.",
        "This is a photo of dermatofibroma.",
        "This is a photo of lentigo NOS.",
        "This is a photo of lentigo simplex.",
        "This is a photo of lichenoid keratosis.",
        "This is a photo of melanoma.",
        "This is a photo of melanoma metastasis.",
        "This is a photo of mucosal melanosis.",
        "This is a photo of neurofibroma.",
        "This is a photo of nevus.",
        "This is a photo of nevus spilus.",
        "This is a photo of normal skin.",
        "This is a photo of other skin lesions.",
        "This is a photo of pigmented benign keratosis.",
        "This is a photo of pyogenic granuloma.",
        "This is a photo of scar.",
        "This is a photo of sebaceous adenoma.",
        "This is a photo of sebaceous hyperplasia.",
        "This is a photo of seborrheic keratosis.",
        "This is a photo of solar lentigo.",
        "This is a photo of squamous cell carcinoma.",
        "This is a photo of vascular lesion.",
        "This is a photo of verruca."
    ],

    'NIH-Chest-X-ray-dataset':[
        "This is a photo of atelectasis.",
        "This is a photo of cardiomegaly.",
        "This is a photo of consolidation.",
        "This is a photo of edema.",
        "This is a photo of effusion.",
        "This is a photo of emphysema.",
        "This is a photo of fibrosis.",
        "This is a photo of hernia.",
        "This is a photo of infiltration.",
        "This is a photo of mass.",
        "This is a photo of no abnormal findings.",
        "This is a photo of nodule.",
        "This is a photo of pleural thickening.",
        "This is a photo of pneumonia.",
        "This is a photo of pneumothorax."
    ],
}
