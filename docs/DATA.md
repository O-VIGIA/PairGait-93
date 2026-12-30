# PairGait-93 data card

**Modality pair** · Color person crops and polarity events from a physical event sensor. Each pair describes the same walk.

| Property | Value |
|---|---|
| Participants | 93, one recording each |
| Split | 23 train / 70 test, identity-disjoint |
| Clips | 184 train / 560 test |
| Frame positions | 23,696 train / 71,530 test |
| Clip lengths | 65–210 positions, median 126 |
| Gallery | 000, one segment per test participant |
| Queries | 045, 090, 135, 180, 225, 270, 315 |
| Missing positions | 20 RGB crops and 554 event regions across the release |

The eight directions are segments of one walk, recorded by paired cameras. They are not eight simultaneous viewpoints. We reserved participants used for detector annotation or follow-up annotation for training. The split is constrained. Keep it fixed when comparing to the paper.

## Sensor and alignment

The event sensor is an IMX636 (1280 × 720). The paired color archive contains person crops indexed at a nominal 30 frames/s. Visible actions provided manual temporal anchors for a per-recording affine fit. The setup lacked a shared hardware trigger and frame timestamps for the crops. The maximum absolute anchor residual was 32.72 ms. The nominal 5.56 ms bin width describes the representation. It does not measure synchronization precision. No pixel registration between cameras is assumed.

## Directory layout

```text
PairGait-93-v1.0/
├── README.md
├── SHA256SUMS
├── manifest.json
├── partition.json
├── protocol.json
├── clips/P001/000.npz
├── ...
└── reference/
    ├── plans.npz
    └── scores.npz
```

Each clip loads with `numpy.load(path, allow_pickle=False)`. The frame axis keeps the original positions within each segment. Positive polarity comes first.

| Array | Storage | Meaning |
|---|---|---|
| `rgb` | uint8 [N,128,128,3] | RGB person crops |
| `voxel` | uint8 [6N,128,128,2] | Six measured bins per frame, clipped, resized and padded |
| `event30fps` | uint8 [N,128,128,2] | Measured full-window counts accumulated separately |
| `rgb_valid` | bool [N] | RGB availability |
| `event_roi_valid` | bool [N] | Valid event crop |
| `event_nonzero` | bool [N] | Event activity flag, distinct from availability |
| `simulated` | uint16 [N−1,2,64,64] | Frozen video simulation, pooled before log compression |

The release removes an all-zero middle channel from the measured arrays. The exporter restores it exactly. Summing resized fine bins need not recover a separately accumulated full window. A valid crop may contain only zeros. Preserve the masks.

## Use and limitations

Intended for approved academic research on gait recognition, sensor comparison and multimodal matching. Results concern closed-set cross-direction identification within one recording. They do not measure identification across visits or verification at operational false-match rates. The same people were examined during earlier studies. Repeated decisions are correlated.

The archive uses pseudonyms. Gait, clothing, faces and surroundings may still permit identification. Store clips, model outputs and biometrics privately. Do not attempt re-identification, redistribution, public sample release or deployment. Keep access limited to the approved team and retention period. Report accidental disclosure privately to the data provider.

[Return to the application instructions](../README.md#dataset-access).

## Download integrity

PairGait-93-v1.0.zip · 2,388,880,279 bytes

SHA-256

    681b915e204338d77bed26e4691eb1d9cc5e9c22eeb2b1b0761b7abeb9f9feed
