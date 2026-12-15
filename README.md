# EE 48012 | Sparse adversarial attacks

CIFAR-10, clean ResNet-18, PyTorch. Run from the repository root on a CUDA GPU. The first run downloads CIFAR-10. Allow time for 100 training epochs and 160 attack steps per eligible batch across all conditions.

## Run

Install with `python -m pip install -r requirements.txt`. Replace OWNER with the GitHub username.

- Train a new model and generate all outputs: `python experiment.py --train --repo https://github.com/OWNER/ee48012-sparse-adversarial-attacks`
- Reuse the saved model: `python experiment.py --checkpoint clean.pt --repo https://github.com/OWNER/ee48012-sparse-adversarial-attacks`

Alternatively open EE48012.ipynb in Google Colab with a GPU, enter the repository URL and run all cells. The notebook embeds both scripts, so no clone or private token is required. Download results.zip and save clean.pt separately before the runtime expires. An interrupted training run must restart. Never commit the dataset or weights.

## Outputs

The second command above regenerates each of the following from clean.pt:

- Table 1, report page 2 and asr.csv: successes, denominator and ASR for all 16 conditions (counts in CSV).
- Figure 1, figure1.png and page 3: first five eligible images, positive Grad-CAM evidence and binary masks.
- Figure 2, figure2.png and page 4: first three eligible images under both objectives with both learned initializations.
- outcomes.csv: one row per correctly classified test image. Column names combine U or T, 256 or 512, then R (random), C (Grad-CAM), LR (learned from random) or LC (learned from Grad-CAM). Values are binary success indicators. Index is zero-based.

## Protocol

Use torchvision ResNet-18 with a 3x3 stride-one stem and no max pool. Inputs are raw RGB tensors. The model applies Self-Study 2 normalization. Supply equivalent weights with torchvision names and a ten-class head. Seed 0 resets before evaluation. Hardware and library versions can affect results. Cross-check the clean accuracy against the course reference of 94-95% and review the generated report before submission.

Grad-CAM uses layer4 and the true logit or true-minus-target margin. Fixed and learned masks share the same random delta and ten projected updates. The learned variant uses straight-through top-k selection. All conditions check the final binary support and pixel budget. The report contains the detailed method and paired percentage-point differences.

References: EE 48012 Week 3, Self-Study 1 and 2, Graded Assignment 1, Selvaraju et al., Grad-CAM (ICCV 2017).
