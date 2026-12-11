# Semantic Segmentation with U-Net

A Colab notebook that trains a U-Net with a pretrained ResNet34 encoder to label every pixel of a CamVid driving scene with one of 32 classes, such as road, car, pedestrian, or sky.

[Open in Colab](https://colab.research.google.com/github/mendresvon/Semantic-Segmentation-with-U-NET-Architecture/blob/main/Semantic_Segmentation_with_U_NET_Architecture.ipynb) · [Portfolio](https://von-mendres-portfolio.vercel.app)

## Context

The notebook was written for an assignment that asked for a full segmentation pipeline: data loading, a model with an explicitly defined network block, training, evaluation, and an exported model. It uses fastai for the training loop and plain PyTorch for the explicit block, and it keeps all saved outputs so you can read the results without running it.

## How it works

1. **Data.** fastai downloads CamVid: 701 labeled frames from driving videos. A random 80/20 split (seed 42) gives the training and validation sets. Frames are resized to 360×480, augmented with fastai's standard transforms (flips, small rotations, zoom, and warp) plus mild lighting changes, and normalized with ImageNet statistics. Batch size is 8.
2. **Model.** `unet_learner` builds a U-Net on a pretrained ResNet34 encoder, with self-attention in the decoder and Mish activations. Training uses mixed precision.
3. **Phase 1, frozen encoder (3 epochs).** The learning-rate finder's valley suggestion (2.5e-5) trains only the decoder.
4. **Phase 2, full fine-tuning (12 epochs).** Everything is unfrozen, with discriminative learning rates from 1e-6 for the early encoder layers up to a tenth of the phase 1 rate for the head. A callback keeps the best epoch.
5. **Export.** The model goes back to FP32 and is saved as `export.pkl` (220 MB) for CPU inference.

## Results

On the validation split, after the final epoch:

| Metric | Value |
| :--- | :--- |
| Pixel accuracy, Void pixels excluded | **83.5%** |
| Pixel accuracy, all pixels | 81.5% |
| Validation loss | 0.701 |

Validation accuracy (Void excluded) rose from 73.6% after the first frozen epoch to 81.5% at the end of phase 1, then to 83.5% after fine-tuning. Validation loss was still falling at the last epoch, so longer training would probably help a little.

**About the "Dice" column.** The notebook logs a metric named `dice_coeff`, but its formula, `2 * matching pixels / (pred pixels + target pixels)`, reduces to plain pixel accuracy over all pixels, Void included. That's the 81.5% in the table. It is not a per-class Dice or IoU score, so read it as accuracy.

## Engineering notes

- **Void pixels are excluded from the main metric.** CamVid marks unlabeled boundary pixels as Void. Counting them would score the model on pixels that have no correct answer, so `acc_camvid` masks them out.
- **The encoder is frozen first.** Training only the decoder at first keeps large early gradients from wrecking the pretrained ResNet34 features. The encoder is unfrozen once the decoder produces reasonable masks.
- **The explicit PyTorch block is a reference, not the trained model.** `DualConv` (two 3×3 convolutions, each followed by BatchNorm and ReLU) is defined in plain `nn.Module` code and printed, to show the U-Net's building block. The network that actually trains is fastai's `unet_learner`.
- **The export is FP32.** Training runs in FP16 to save GPU memory, but FP16 weights are slow or unsupported on many CPUs, so the model is converted back before export.

## Project layout

```text
Semantic_Segmentation_with_U_NET_Architecture.ipynb   The full pipeline, with saved outputs
README.md
```

## Running locally

The notebook expects Colab with a GPU runtime:

1. Open it with the Colab link above and switch the runtime to a GPU.
2. Run all cells in order. The first cell installs the latest fastai, and the second downloads CamVid (about 600 MB).

The saved run used a T4 and took about a minute per epoch, roughly 15 minutes for all 15 epochs. `export.pkl` is written to the Colab session and isn't stored in this repo.

## Status & boundaries

Finished assignment. Some limits to keep in mind when reading the numbers:

- **The validation set is optimistic.** CamVid frames come from a few continuous videos, and the random split puts near-identical neighboring frames in both training and validation. A split by video sequence would give a lower, more honest score.
- **The best epoch was chosen on the validation set.** The best and final epochs happen to be the same (the last one), but there's no separate test set.
- **No per-class scores.** Accuracy is pooled over all classes, so small classes like pedestrians and signs barely move it.
