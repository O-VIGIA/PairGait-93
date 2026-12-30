# Reproduce the PairGait-93 study

Run the commands from the repository root. Keep all data, logs, weights and similarity matrices outside this repository. The code never downloads the controlled dataset.

## Environment

Use Python 3.8+ with a compatible NumPy. The original runs used Python 3.8, NumPy 1.24.4, PyTorch 1.10.0+cu111 and torchvision 0.11.0+cu111. For retraining, install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) for your platform. The code imports torchvision's BasicBlock and uses no pretrained RGB or event teacher.

```bash
python -m pip install -r requirements.txt
python analyze.py --demo
python -m unittest discover -s tests -v
```

The demo needs only NumPy. Model tests run on synthetic inputs and are skipped without PyTorch and torchvision. Change the two paths below to approved private storage. Use a ZIP64-capable extractor.

```bash
export PG="/private/PairGait-93-v1.0"
export RUN="/private/pairgait-runs"
(cd "$PG" && sha256sum -c SHA256SUMS)
```

## 1. Replay the reference scores

This is the fastest way to check the paper. It needs no checkpoints or GPU. The controlled score bank contains five aligned cosine matrices, each shaped [3 assignments, 3 seeds, 490 queries, 70 gallery identities]. The replay uses the two crossed assignments and excludes center windows.

```bash
python analyze.py --scores "$PG/reference/scores.npz" --output "$RUN/reference.json"
```

Compare with the [aggregate reference](results.json). Expected entries include 2,741 RGB hits, 2,868 measured fusion hits, 2,808 simulated fusion hits and 53 versus 26 joint rescues at fixed measured values. Small floating-point differences can occur. The paired percentile intervals use 10,000 draws over query participants, preserve the 42 decisions per participant and condition on the trained models and gallery.

| Output | What it checks |
|---|---|
| `table_iii` | Standalone and fused Rank-1, corrections, harms and paired gaps |
| `table_iv` | RGB errors blocked by a shared rival, incompatible weights and missed opportunities |
| `joint_errors` | The four cells behind the 53-to-26 comparison in Fig. 1 |
| `E_minus_V`, `E_minus_D` | Symmetric order and value contributions to two contrasts |
| `uniform_reference` | Exact expected hits under uniform reassignment, as in supplementary Table XI |

## 2. Train and evaluate

**Run on one authorized GPU.** Set your environment to expose just that device. The commands below expect one visible GPU. Use `--device cpu` for a CPU environment. The full run fits 15 independent final checkpoints. It loads one signal and split at a time, so allow several GB of host memory.

```bash
python run.py train --data "$PG" --out "$RUN" --device cuda
python run.py score --data "$PG" --out "$RUN" --device cuda
python analyze.py --scores "$RUN/scores.npz" --output "$RUN/retrained.json"
```

To train a single job, add `--arm E --seed 20261020` to the train command. Rerunning the full command skips complete, compatible checkpoints. An interrupted job starts again at step one. Use a separate output folder for changed recipes. Scoring requires all 15 final states. No validation or test metric selects a checkpoint. Keep the reference score file out of training and tuning.

| Code | Input at training | Encoder and inference |
|---|---|---|
| R | First valid frame in each 30-position window | Single-frame encoder. Average normalized post-neck frame descriptors and normalize again |
| B | All valid RGB positions | Temporal RGB control |
| D | 29 signed adjacent differences | Separate positive and negative changes |
| V | 29 simulated intervals | Fixed simulation generated from paired video |
| E | 29 measured intervals | Six bins spanning adjacent frame centers |

B, D, V and E use the same temporal architecture with a bidirectional state space kernel and pre-neck part embeddings. R, B, D and V use RGB validity. E uses RGB and event crop availability at both endpoints, without reading RGB pixels. D and V require two valid RGB endpoints. Invalid positions remain on the time axis.

**Preprocessing.** RGB is averaged over 2×2 cells and rounded. For D, subtract successive channel means scaled to [0,1]. For E, start at bin 6t+3, accumulate six bins over 2×2 cells and divide each polarity by 24. V supplies the corresponding pooled sums. Both use log(1+x) with a half-precision cache round trip. A zero middle channel separates the two polarities. All normalizers use valid training pixels.

**Simulation.** V comes from the 128-pixel moving RGB crops. Super SloMo adds five intermediate frames per interval, followed by v2e at nominal 180 Hz. The simulator resets at gaps. Both polarity thresholds are 0.2 with standard deviation 0.03, cutoff 200 Hz, leak 0.3 Hz, no shot noise or refractory period. The control is provided as computed. No interpolation weights or simulator installation are needed. Measured data are cropped after sensing, which limits the interpretation of this comparison.

**Fixed plans.** Each of three seeds (20261020–22) supplies 2,000 batches with four subjects and two directions each. B, D, V and R use the video schedule. The measured schedule was drawn under joint crop availability and adjusted to the nearest valid start when necessary. Reuse these plans to preserve the original draw order. The optimizer is AdamW, with weight decay 0.0001, cosine decay from 0.001 to 0.0001, and gradient clipping at 5. The objective adds cross-entropy at logit scale 16 and batch-hard triplet loss with margin 0.2.

**Scoring.** Each seed supplies first, last and center descriptors. Gallery direction stays 000 for all assignments. The primary comparison swaps which end of the clips is used for gallery and query. Queries run in seven direction blocks with test participants in gallery order. Gallery columns and true labels are fixed across matchers. Fuse with equal weights. Numerical differences across hardware and library versions can affect reruns. The saved bank is the reference for reproducing the analysis separately from retraining.

## 3. Optional OpenGait layout

```bash
python export_opengait.py --data "$PG" --out "$RUN/opengait"
```

Allow roughly 40 GB of extra free space. This creates `{rgb,voxel,event30fps}/P001/00-walk/000/sequence.pkl` and matching `masks/.../sequence.npz` files. Set the partition to the exported `partition.json`, the class count to 23 and the event root to `voxel/`. This helper exports the data layout only. Configure sampling and evaluation for your chosen external model. Read only trusted local pickle exports.

## Scope

This repository supports the primary PairGait-93 study and score diagnostics. The architecture module also exposes matched temporal filter variants for adaptation. Their original ablation protocols used different admissibility masks. Simply swapping an encoder here does not reproduce those supplementary runs.
