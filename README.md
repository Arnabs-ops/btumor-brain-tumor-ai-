# BraTS 2021: Multimodal Tumor Segmentation

A high-performance pipeline for segmenting brain tumors in 3D MRI scans using MONAI and PyTorch.

## Current Project Status
- ✅ **Data Access**: High-speed local caching implemented via `kagglehub`.
- ✅ **Architecture**: SegResNet (Residual-based Encoder-Decoder) configured for multi-label region segmentation.
- ✅ **Implementation**: Robust dataloading with `CacheDataset` and advanced medical imaging transforms.
- 🏗️ **Training**: Ready for full-scale training on 1251 subjects.

## Key Strategies
- **Region-based Prediction**: Targeting Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET) instead of mutually exclusive classes.
- **Clinical Evaluation**: Using both Dice Score and 95th Percentile Hausdorff Distance (HD95).
- **Fast Prototyping**: Local cache-based "streaming" to bypass Google Drive sync bottlenecks.

---
*Main Pipeline: `brat.ipynb`* | *Prototype Bits: `imp.ipynb`* | *Ideation: `id.md`*
