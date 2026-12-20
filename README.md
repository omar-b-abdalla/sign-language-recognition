# Saudi Sign Language recognition from pose

ICS 471 (Deep Learning) group project, KFUPM, fall 2025 (term 251). This repository holds Omar Abdalla's part of the work.

The course's project description is in [`docs/project-handout.pdf`](docs/project-handout.pdf).

The task: given the body, hand, face and lip keypoints of a person signing (86 points per frame), write out the Saudi Sign Language sentence they signed. The data is the [Isharah](https://arxiv.org/abs/2506.03615) dataset, about 14,000 videos of 1,000 sentences by 18 signers, evaluated signer-independently: the test signers never appear in training. The score is word error rate (WER), lower is better.

There are two parts.

## 1. AutoSign: pose straight to text

[`autosign/`](autosign/) is a re-implementation of the AutoSign idea: a pose encoder feeds a GPT-2 decoder, which writes the sentence one token at a time, with no gloss labels and no CTC.

The first versions suffered posterior collapse: the decoder ignored the pose input and wrote the same likely sentence for every video. The fixes were a stronger visual projector with a learned scale, five warm-up epochs that train only the visual side, then progressive unfreezing of the decoder, a lower learning rate (5e-5), and generation settings that discourage repetition.

**Result:** dev WER fell from 90.0% after the first epoch to **61.7%** after 24 epochs.

| File | What it is |
|---|---|
| `autosign.ipynb` | The full Colab notebook with outputs: data, augmentation, model, training |
| `autosign.py` | The model |
| `trainer.py` | Training with progressive unfreezing and evaluation |
| `training_loop.py` | The training cell with the final hyperparameters |

## 2. Fixing the Pose86K-CSLR baseline

The course baseline is [Pose86K-CSLR-Isharah](https://github.com/gufranSabri/Pose86K-CSLR-Isharah), a transformer with CTC. Trained as published with skeleton augmentation added, it never got its WER below 100% (the predictions collapsed to one or two short phrases). [`cslr-patches/ANALYSIS.md`](cslr-patches/ANALYSIS.md) traces why: the padding added to batch variable-length sequences was never masked in self-attention, so the model attended to padding.

The upstream repository has no license, so its code is not copied here. [`cslr-patches/pose86k-fixes.patch`](cslr-patches/pose86k-fixes.patch) holds the changes instead: the padding mask through the encoder, training-loop fixes, and small compatibility fixes for current PyTorch.

```bash
git clone https://github.com/gufranSabri/Pose86K-CSLR-Isharah.git
cd Pose86K-CSLR-Isharah
git checkout 7426532
git apply ../cslr-patches/pose86k-fixes.patch
```

`train_pose86k_colab.ipynb` is the Colab notebook used to train it; its outputs are from the run before the fixes.

## Data

Isharah is distributed by its authors ([dataset page](https://snalyami.github.io/Isharah_CSLR/)); it is not included here. The notebooks expect it in Google Drive.
