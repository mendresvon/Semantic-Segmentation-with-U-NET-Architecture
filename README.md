# Semantic Segmentation with U-Net Architecture

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mendresvon/Semantic-Segmentation-with-U-NET-Architecture/blob/main/Semantic_Segmentation_with_U_NET_Architecture.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![fastai](https://img.shields.io/badge/fastai-Deep_Learning-blue)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end deep learning pipeline that trains a U-Net to classify every pixel of a driving-scene image (road, car, pedestrian, sky, etc.) using the CamVid dataset. Built with PyTorch and fastai, going from a frozen-encoder baseline to a fully fine-tuned network.

## Results

| Metric | Value |
| :--- | :--- |
| Validation Accuracy (`acc_camvid`) | **83.54%** |
| Dice Coefficient | **0.8152** |
| Validation Loss | 0.7007 |

Accuracy ignores "Void" (unlabeled boundary) pixels so the score reflects genuine per-class classification quality rather than being inflated by background.

## Approach

- **Backbone:** U-Net with a pre-trained ResNet34 encoder, trained on the 32-class CamVid label set (701 images).
- **Two-phase training:** the decoder head is trained first with the encoder frozen (3 epochs), then the full network is unfrozen and fine-tuned end-to-end with differential learning rates so the encoder adapts to driving scenes without catastrophic forgetting.
- **Architecture transparency:** the core double-convolution block is also implemented explicitly in native PyTorch (`nn.Module`) alongside the fastai `unet_learner`, so the underlying mechanics aren't hidden behind the framework.
- **Optimizations:** self-attention layers for spatial awareness and the Mish activation function for smoother gradients.
- **Deployment:** final weights are cast back to FP32 and exported to `export.pkl` for lightweight CPU inference (e.g. a Gradio app or Hugging Face Space).

## Running It

The notebook is designed to run on Google Colab with a GPU runtime:

1. Open `Semantic_Segmentation_with_U_NET_Architecture.ipynb` in Colab (badge above) and select a GPU runtime.
2. Run all cells sequentially — the CamVid dataset (~700MB) downloads automatically via fastai's `untar_data`.
3. Training takes roughly 5-6 minutes per epoch on a T4 GPU.

## Tech Stack

PyTorch · fastai · ResNet34 · NumPy · Matplotlib
