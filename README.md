# Medical Imaging with PyTorch

End-to-end deep learning pipelines for medical image analysis, from DICOM and NIfTI preprocessing to trained and evaluated classification and segmentation models.

## Overview

This repository demonstrates practical medical imaging workflows covering different modalities, tasks, and clinical applications. Built with PyTorch and PyTorch Lightning on Google Colab.

Every result below is copied from the output saved in the notebook itself. "±" is the standard deviation across validation patients; bracketed ranges are Wilson 95% confidence intervals.

| Notebook | Task | Modality | Key Techniques | Validation Result |
|----------|------|----------|----------------|-------------------|
| `03-Preprocessing` | Data preparation | CT and MRI (NIfTI) | Loading, orientation, CT Hounsfield units vs. MRI normalization | — |
| `04-Pneumonia-Classification` | Binary classification | Chest X-ray (DICOM) | ResNet18 transfer learning, class-weighted loss, CAM | Recall 0.51, precision 0.64 at threshold 0.5 |
| `06-Atrium-Segmentation` | 2D segmentation | Cardiac MRI (NIfTI) | U-Net, Dice loss | Dice 0.87 on slices containing atrium (3 patients) |
| `07-Lung-Tumor-Segmentation` | 2D segmentation | Chest CT (NIfTI) | Weighted sampling, BCE loss | Soft Dice 0.28 (see Known Limitations) |
| `08-3D-Liver-Tumor-Segmentation` | **3D segmentation** | Abdominal CT (NIfTI) | **3D U-Net, TorchIO, multi-class** | **Liver Dice 0.94 ± 0.03; tumor Dice median 0.69** |

---

## Pneumonia Detection

Binary classifier for detecting pneumonia from chest X-rays.

**Dataset:** [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge), the full training set of 26,684 DICOM images (20,993 training, 5,691 validation)

**Clinical relevance:**
- Pneumonia causes >15% of deaths in children under 5 globally
- 920,000 children under 5 died from pneumonia in 2015
- Rapid, accurate diagnosis is critical for treatment

**Highlights:**
- DICOM preprocessing pipeline (pydicom)
- Transfer learning from ImageNet (ResNet18)
- Class-weighted loss for the imbalanced classes (23.7% pneumonia in training, 18.0% in validation)
- Data augmentation for medical images
- Class Activation Maps (CAM) for model interpretability

**Results (validation set, n = 5,691, threshold 0.5):**

| Metric | Value |
|--------|-------|
| Recall (sensitivity) | 0.514 (528/1,027) [0.484–0.545] |
| Precision | 0.639 (528/826) [0.606–0.671] |
| Specificity | 0.936 (4,366/4,664) [0.929–0.943] |
| F1 | 0.570 |
| Accuracy | 0.860 [0.851–0.869] |
| Accuracy of always predicting "normal" | 0.820 [0.809–0.829] |

Accuracy is the wrong yardstick here: a model that never predicts pneumonia already scores 0.82. At the default threshold the model misses 499 of 1,027 pneumonia cases. Lowering the threshold trades false alarms for sensitivity:

| Threshold | Precision | Recall | F1 |
|-----------|-----------|--------|----|
| 0.50 | 0.639 | 0.514 | 0.570 |
| 0.25 | 0.476 | 0.748 | 0.582 |
| 0.10 | 0.349 | 0.904 | 0.503 |

The right operating point is a clinical choice between missed pneumonia and false positives, not a property of the model.

---

## Left Atrium Segmentation

Pixel-wise segmentation of the left atrium from cardiac MRI.

**Dataset:** [Medical Segmentation Decathlon - Task02_Heart](http://medicaldecathlon.com/), 20 patients split by patient (17 training, 3 validation)

**Clinical relevance:**
- Atrial fibrillation ablation planning
- Left atrial volume measurement (cardiovascular risk factor)

**Highlights:**
- U-Net encoder-decoder architecture
- Dice loss for segmentation
- Albumentations for synchronized image-mask augmentation
- 3D volume visualization

**Results:**
- The validation Dice logged during training (best 0.61) was misleading: the Dice computation penalized slices with no atrium, which make up 41% of the validation slices.
- Evaluated separately, the model reaches **Dice 0.865 on the 200 validation slices that contain atrium**, and correctly leaves 95.0% of the 139 empty slices empty (5.0% false-positive rate).
- 8 of the 200 atrium slices (4.0%) score Dice below 0.5.
- Caveat: these slices come from only 3 validation patients, so they are not independent samples.

---

## Lung Tumor Segmentation

Segmentation of lung tumors from CT scans, addressing severe class imbalance.

**Dataset:** [Medical Segmentation Decathlon - Task06_Lung](http://medicaldecathlon.com/), split by patient (the last 6 patients held out for validation; 1,283 validation slices)

**Clinical relevance:**
- Lung cancer is the leading cause of cancer death worldwide
- Automated segmentation assists radiologists in treatment planning

**Highlights:**
- CT normalization (Hounsfield units)
- **WeightedRandomSampler** to handle extreme class imbalance (tumor appears in 10.5% of training slices and in far fewer than 1% of voxels)
- BCE loss (more stable than Dice for tiny objects)
- 3D volume prediction and visualization

**Results:**
- Soft Dice of **0.28**, pooled over all validation slices (probabilities, not thresholded masks), from the epoch-2 checkpoint.
- This model is not yet good. The checkpoint was chosen by a validation Dice averaged over batches (best 0.031), which empty slices distort in the same way as in the atrium notebook, so the checkpoint choice itself is unreliable. See Known Limitations for the fix.

---

## 3D Liver & Tumor Segmentation ⭐

**The capstone project:** true 3D volumetric segmentation with multi-class output.

**Dataset:** [Medical Segmentation Decathlon - Task03_Liver](http://medicaldecathlon.com/), 123 patients resampled to 256×256×Z and split by patient (98 training, 25 validation)

**Clinical relevance:**
- Liver cancer is the 6th most common cancer worldwide
- Surgical planning for tumor resection
- Radiation therapy targeting
- Liver volumetry for transplant assessment

**What makes this different:**

| Previous Notebooks | This Notebook |
|-------------------|---------------|
| 2D convolutions (Conv2d) | 3D convolutions (Conv3d) |
| Binary segmentation | Multi-class (background/liver/tumor) |
| Standard augmentation | TorchIO for 3D transforms |
| Full images | Patch-based training (128³) |

**Highlights:**
- **3D U-Net** (5.8 M parameters) trained from random initialization, with trilinear upsampling
- **Combined loss:** Cross-Entropy + Dice
- **TorchIO** for 3D medical image handling
- Patch-based training for memory efficiency
- Mixed precision (float16) on an A100 GPU

**Results (all 25 validation patients, evaluated per patient on the resampled volumes):**

| Measure | Value |
|---------|-------|
| Mean Dice over the three classes, as logged during training | 0.848 (best epoch); training 0.845 |
| Liver Dice | **0.937 ± 0.029** (range 0.836–0.971) |
| Tumor Dice, all 22 patients with tumor | **median 0.691**, mean 0.504 ± 0.343 |
| Tumor Dice, the 19 patients with more than 100 tumor voxels | 0.579 ± 0.307 |

Tumor results are bimodal: 11 of the 22 patients with tumor score Dice of 0.7 or higher, while 7 score below 0.1, 3 of them exactly 0 (tumor missed entirely). The 3 patients excluded from the n = 19 summary are those with the smallest tumors (100 voxels or fewer), which is where the model struggles most. Per-patient scores are printed in the notebook.

---

## Technical Stack

```
pytorch
pytorch-lightning
torchvision
torchio           # 3D medical imaging
nibabel           # NIfTI format
pydicom           # DICOM format
albumentations    # 2D augmentation
numpy
matplotlib
```

## Setup

```bash
pip install torch torchvision pytorch-lightning torchio nibabel pydicom albumentations
```

## Key Concepts Covered

| Concept | Where |
|---------|-------|
| DICOM vs NIfTI formats | Pneumonia vs Atrium/Lung/Liver |
| CT vs MRI normalization | Hounsfield units vs z-score |
| Transfer learning | Pneumonia (ResNet18) |
| U-Net architecture | Atrium, Lung, Liver |
| 2D vs 3D convolutions | Lung (2D) vs Liver (3D) |
| Dice vs BCE vs Combined loss | Task-dependent selection |
| Class imbalance handling | WeightedRandomSampler, class-weighted loss, Dice loss |
| Patch-based training | Liver (memory optimization) |
| Model interpretability | CAM (Pneumonia) |
| Metric pitfalls | Accuracy under class imbalance (Pneumonia), Dice on empty slices (Atrium, Lung) |

## Known Limitations

- **One train/validation split per task**, with no separate test set and no cross-validation; results may shift with a different split.
- **Small validation sets:** 3 patients for the atrium and 6 for the lung tumor.
- **Lung tumor model under-performs.** Next steps: select checkpoints on Dice pooled over tumor-containing slices, threshold the predictions, and report Dice per patient.
- **Pneumonia classifier misses about half of pneumonia cases** at the default threshold (recall 0.514).
- **Liver tumor segmentation fails on small tumors:** 7 of 22 patients with tumor score Dice below 0.1.
- Research and teaching code on public datasets; not validated for clinical use.

## Lessons Learned

1. **Data matters more than models:** preprocessing, augmentation, and class balancing are critical
2. **Domain knowledge > generic ML:** understanding Hounsfield units, anatomical priors, and clinical metrics
3. **Loss function selection is task-dependent:** BCE for tiny objects, Dice for imbalanced segmentation, combined for multi-class
4. **3D is expensive:** patch-based training, mixed precision, and memory optimization are essential
5. **TorchIO APIs change:** custom Dataset classes are more portable than Queue-based pipelines
6. **Check the metric before trusting it:** in two of these notebooks the headline validation metric misreported performance (accuracy under class imbalance; Dice scored on empty slices), and an average can hide the cases a model misses entirely

## Acknowledgments

- Datasets: [Medical Segmentation Decathlon](http://medicaldecathlon.com/), [RSNA](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge)
- Course: Pierian Data, AI for Medical Imaging. The notebooks were substantially reworked and modernized for PyTorch 2.0+, Lightning 2.0+ and TorchIO 0.21, and the RSNA pneumonia analysis was run on the full competition training set from Kaggle.

## Author

Christopher Gaughan, Ph.D.  
(https://github.com/christophergaughan)

---

*Built with PyTorch and PyTorch Lightning on Google Colab (A100 GPU).*
