# CL_FL36Crops_Fleet_FedAvg

**Phase 2 item `Fleet_Continual_Learning` - S-verification (works + converges on simple data) on FL36 object crops with four corruptions**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| Fleet_Continual_Learning | M01 perception.observed_attribute (crop classifier) | supervised (continual adaptation, federated) | adapted | pass | 0.899 mean over 4 seeds (range 0.894 - 0.901) |

## Method

A ResNet-18 (random init) is trained on clean crops. Four robots each receive a stream of one corruption (blur, low contrast, Gaussian noise, JPEG q8); in each of 3 rounds every robot fine-tunes its copy for 300 steps on new data of its stream and the server averages the weights. v2 keeps each robot's BatchNorm weights and statistics local (FedBN) and evaluates domain d with robot d's BatchNorm; v1 averaged everything, and the low-contrast robot then collapsed (0.06-0.11) because its BatchNorm statistics differ most. Value = mean accuracy over the four corrupted test sets; minimum = base model + 0.05. Clean accuracy (forgetting) and the shared-BN result are in the details.

Paper: McMahan et al., FedAvg (arXiv:1602.05629); Li et al., FedBN (arXiv:2102.07623)

## Results (FL36 crops 64 px (16,000 train / 3,000 test); half for the base model, half split into four robot streams)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| w3v2_fleet | 777 | pass | acc_mean_4_domains | 0.901 | 0.025 -> 0.010 | 0.10 | peak_vram_gb=1.090 |
| w3v2_fleet_s778 | 778 | pass | acc_mean_4_domains | 0.901 | 0.024 -> 0.010 | 0.10 | peak_vram_gb=1.090 |
| w3v2_fleet_s779 | 779 | pass | acc_mean_4_domains | 0.899 | 0.023 -> 0.011 | 0.10 | peak_vram_gb=1.090 |
| w3v2_fleet_s780 | 780 | pass | acc_mean_4_domains | 0.894 | 0.022 -> 0.010 | 0.10 | peak_vram_gb=1.090 |

Reference - v1: plain FedAvg of all weights:

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| w3_fleet | 777 | pass | acc_mean_4_domains | 0.691 | 0.024 -> 0.012 | 0.10 | peak_vram_gb=1.050 |
| w3_fleet_s778 | 778 | fail(below_min) | acc_mean_4_domains | 0.672 | 0.026 -> 0.010 | 0.10 | peak_vram_gb=1.050 |
| w3_fleet_s779 | 779 | fail(below_min) | acc_mean_4_domains | 0.657 | 0.025 -> 0.010 | 0.10 | peak_vram_gb=1.050 |
| w3_fleet_s780 | 780 | fail(below_min) | acc_mean_4_domains | 0.683 | 0.023 -> 0.010 | 0.10 | peak_vram_gb=1.050 |
| w3_fleet_s781 | 781 | pass | acc_mean_4_domains | 0.679 | 0.026 -> 0.010 | 0.10 | peak_vram_gb=1.090 |
| w3_fleet_s782 | 782 | fail(below_min) | acc_mean_4_domains | 0.685 | 0.025 -> 0.011 | 0.10 | peak_vram_gb=1.090 |
| w3_fleet_s783 | 783 | fail(below_min) | acc_mean_4_domains | 0.708 | 0.025 -> 0.010 | 0.10 | peak_vram_gb=1.090 |
| w3_fleet_s784 | 784 | fail(below_min) | acc_mean_4_domains | 0.686 | 0.025 -> 0.012 | 0.10 | peak_vram_gb=1.090 |

## Known failures - challengers welcome

These runs of this repository did not pass the S rule. They are kept as they are: no tuning was done after the failure. The mean in the Status table uses the passing runs only, so read it together with this table. The verdict, the reason and the full logs (`results/<run>/result.json`, `loss.jsonl`) are published so that the failure can be checked.

| run | seed | S verdict | reason / value |
|---|---|---|---|
| w3_fleet_s778 | 778 | fail(below_min) | 0.67225 < 0.7057 |
| w3_fleet_s779 | 779 | fail(below_min) | 0.6571750000000001 < 0.6845 |
| w3_fleet_s780 | 780 | fail(below_min) | 0.682925 < 0.6965 |
| w3_fleet_s782 | 782 | fail(below_min) | 0.6848500000000001 < 0.6936 |
| w3_fleet_s783 | 783 | fail(below_min) | 0.70785 < 0.7243 |
| w3_fleet_s784 | 784 | fail(below_min) | 0.6859 < 0.694 |

**Looking for challengers.** If you can make this method converge or pass on the same data and budget - a fix, a better setting, a bug report in `code/` - please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files. The S rule above is the bar; a run that meets it will be added to this table with credit.

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| w3v2_fleet_model.pth | w3v2_fleet | `b6844e652ff437dc2d1184848093c9ab0396da72dba782148024e499a0d3c1e4` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python p2_w3.py --method fleet --name w3v2_fleet --fedbn 1
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
