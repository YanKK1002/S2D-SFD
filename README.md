# S²D-SFD

S²D-SFD is a semi-supervised image dehazing method that uses two-stage training. The first stage uses labeled data for pretraining, and the second stage introduces unlabeled data for joint spatial- and frequency-domain distillation.

## Datasets

**The labeled training datasets can be obtained from the following links:**

- [I-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire18/i-haze/)
- [O-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/)
- [Dense-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire19/dense-haze/)
- [NH-HAZE](https://data.vision.ee.ethz.ch/cvl/ntire20/nh-haze/)

Each dataset is sorted by its original image indices. The last 5 pairs are placed in test/, and the remaining pairs are placed in train/. For each pair, the hazy and clear images are placed in hazy/ and clear/, respectively.

**The unlabeled training datasets can be obtained from the following links:**

- [URHI](https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2)

The URHI split can be found in urhi_train.txt and urhi_val.txt.

**The test datasets can be obtained from the following links:**

- [RTTS](https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2)
- [RDDTS](https://github.com/GrokCV/HazyDet#hazydet)

```
S2D-SFD/
└── datasets/
    ├── labeled/
    │   ├── I-HAZE/
    │   │   ├── train/
    │   │   │   ├── hazy/
    │   │   │   └── clear/
    │   │   └── test/
    │   │       ├── hazy/
    │   │       └── clear/
    │   ├── O-HAZE/
    │   │   ├── train/
    │   │   │   ├── hazy/
    │   │   │   └── clear/
    │   │   └── test/
    │   │       ├── hazy/
    │   │       └── clear/
    │   ├── Dense-HAZE/
    │   │   ├── train/
    │   │   │   ├── hazy/
    │   │   │   └── clear/
    │   │   └── test/
    │   │       ├── hazy/
    │   │       └── clear/
    │   └── NH-HAZE/
    │       ├── train/
    │       │   ├── hazy/
    │       │   └── clear/
    │       └── test/
    │           ├── hazy/
    │           └── clear/
    ├── unlabeled/
    │   └── URHI/
    │       ├── train/
    │       └── val/
    └── test/
        ├── RTTS/
        ├── Fattal/
        └── RDDTS/
```

Before training, please make sure that the datasets are correctly structured as shown above.

## Training and Inference

Run the code in the following order.

1. Stage 1 training: `python S2D-SFD-main/stage1_train.py`
2. Stage 1 weight selection: `python S2D-SFD-main/stage1_select_weights.py`
3. Stage 2 training: `python S2D-SFD-main/stage2_train.py`
4. Stage 2 weight selection: `python S2D-SFD-main/stage2_select_weights.py`
5. Stage 2 testing: `python S2D-SFD-main/stage2_test.py`
