Dynamic Mixture of Multimodal Fusion Networks for Cancer diagnosis and prognosis
===========
UniSurv: Unifying Genomic Feature Generation via Diffusion Transformer for Robust Multimodal Survival Prediction

<img src="framework.jpg" width="1000px" align="center" />

**Introduction:** This repository contains the official implementation of the paper "UniSurv: Unifying Genomic Feature Generation via Diffusion Transformer for Robust Multimodal Survival Prediction".

## Updates:
* 2025 Dec. 5th: Uploaded the codes and updated README.

## Pre-requisites:
* Linux (Tested on Ubuntu 20.04)
* NVIDIA GPU (Tested on Nvidia GeForce RTX 3090Ti)

## Dependencies:
```bash
torch
torchvision
scikit-survival
numpy
h5py
scipy
scikit-learning
pandas
nystrom_attention
admin_torch
loralib
```

## Preprocessing
Thanks to the great work of [CLAM](https://github.com/mahmoodlab/CLAM/tree/master). In this step, we used codes of [CLAM](https://github.com/mahmoodlab/CLAM/tree/master). Please refer to their original repository on how to process your WSIs into features.

The data used for training, validation and testing are expected to be organized as follows:
```bash
DATA_ROOT_DIR/
    ├──DATASET_1_DATA_DIR/
        └── pt_files
                ├── slide_1.pt
                ├── slide_2.pt
                └── ...
    ├──DATASET_2_DATA_DIR/
        └── pt_files
                ├── slide_a.pt
                ├── slide_b.pt
                └── ...
    └──DATASET_3_DATA_DIR/
        └── pt_files
                ├── slide_i.pt
                ├── slide_ii.pt
                └── ...
    └── ...
```

### Genomic Data and task labels
The genomic data and survival labels are from [MCAT](https://github.com/mahmoodlab/MCAT/tree/master).

### GPU Training on TCGA-GBMLGG Dataset for survival prediction Using Our Default Settings
Run the following script:
``` shell
CUDA_VISIBLE_DEVICES=0 python main.py --apply_sig --wsi_compressor_type km_perceiver --dit_type uni_dit --training_mode s123 --use_moe --gating_type sparse --results_dir ./path_to_result_dir/ --dataset gbmlgg --mome_gating_network CosMLP --data_root_dir /path_to_WSI_feature_root_dir/ --task_type survival
```
Simply replace the `gbmlgg` with your desired datasets to conduct experiments on different datasets.

## Issues
- Please report all issues on GitHub.

## Acknowledgement
This repository is built upon [CLAM](https://github.com/mahmoodlab/CLAM/tree/master), [MCAT](https://github.com/mahmoodlab/MCAT/tree/master), [DiT](https://github.com/facebookresearch/DiT/). Thanks again for their great works!
