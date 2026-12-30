<div align="center">

# PairGait-93

### Why Fusion Can Succeed When Both Matchers Fail in RGB–Event Gait Recognition

**93 walkers** · **744 paired clips** · **2 physical sensors** · **1 question about the wrong answers**

[Try the example](#a-three-person-example) · [Paper results](#what-changed-on-pairgait-93) · [Request data](#dataset-access) · [Reproduce the study](docs/REPRODUCE.md) · [中文](README.zh-CN.md)

</div>

RGB ranks the right person **fourth**. The event camera puts them **second**. Average the scores, and the same person comes **first**.

What did each matcher get right about the other one's mistake?

<p align="center">
  <img src="assets/teaser.png" width="570" alt="An example where two wrong rankings fuse into a correct match. Of 98 joint errors, 22 are corrected under both assignments, 31 only under the original, 4 only after reassignment, and 41 under neither."/>
</p>

In the example above, RGB favors rival *j*. Events rule out *j* but favor *k*. RGB rules out *k*. The decisive question is whether the two margins add up in the walker's favor **against every rival**.

We built **PairGait-93** to compare physical event measurements and video-derived alternatives on the same walks. **Rival Margin Analysis** (RMA) lets you keep every score value fixed and change only which rival receives it. This repository includes the analysis, the five matchers for the main comparison, and a controlled-access research dataset.

## A three-person example

Try the idea with NumPy alone. No recordings, weights or GPU are needed.

```bash
python -m pip install -r requirements.txt
python analyze.py --demo
```

| Similarity | True walker | Rival j | Rival k | Winner |
|:--|--:|--:|--:|:--|
| Video | 0.00 | **0.20** | −0.30 | j |
| Events | 0.00 | −0.30 | **0.20** | k |
| Equal average | **0.00** | −0.05 | −0.05 | True walker |

In this synthetic example, any event weight strictly between 0.4 and 0.6 works. Swap the two rival event scores. The event matcher still ranks the walker second. Now *j* beats the walker in both lists, and **no convex weight** can rescue the match.

```python
from rma import analyze, decompose

video = [0.0, 0.2, -0.3]
events = [0.0, -0.3, 0.2]
other_order = [0.0, 0.2, -0.3]

trial = analyze(video, events, target=0)
print(trial["joint_rescue"][0])  # True
print(trial["lower"][0], trial["upper"][0])  # 0.4 0.6
print(decompose(video, events, other_order, target=0)["order_effect"][0])  # 1.0
```

For your own matchers, supply two similarity matrices with identical gallery columns and one true column per query. [Mathematical assumptions and tie handling](docs/METHOD.md).

## What changed on PairGait-93?

The fixed RGB anchor gets **93.231%** Rank-1. Its 199 errors let us ask two different questions. How often can an auxiliary identify the walker alone? How often does it help RGB choose correctly?

| Auxiliary input | Alone (%) | With RGB (%) | RGB errors corrected | Correct RGB hits lost | Net hits |
|:--|--:|--:|--:|--:|--:|
| Second RGB encoder | **93.878** | 94.252 | 43 | 13 | +30 |
| Signed frame differences | 75.238 | 94.558 | 73 | 34 | +39 |
| Simulated events | 66.871 | 95.510 | 77 | 10 | +67 |
| Measured events | 65.306 | **97.551** | **135** | **8** | **+127** |

**The weaker standalone matcher helped more.** Measured events trailed frame differences by 9.93 percentage points alone, yet led by 2.99 points after fusion. Against the tested video simulation, measured fusion gained 2.04 points (paired 95% interval 0.61–3.74).

**Keep the scores. Change their owners.** Of the 98 decisions both RGB and measured events got wrong, averaging corrected 53. Reassigning the measured rival scores in simulated order left only 26 corrections on those same trials. This is a label-based diagnostic. Ordinary identification just averages cosine scores.

These are 2,940 repeated decisions on **70 held-out participants**. Each person has one recording. This comparison concerns cross-direction identification within that recording and this particular crop-based simulation. It does not establish cross-session robustness or a general advantage over every simulator. [Inspect the aggregate results](docs/results.json).

## Dataset access

PairGait-93 pairs RGB crops with measured polarity events from the same walk. It contains **95,226 frame positions** and **571,356 fine event bins** across eight walking directions. The paper split uses 23 participants for training and 70 for testing. Direction 000 supplies the gallery.

**For approved academic research only.** Download the blank application [fillable PDF](docs/PairGait-93-Access.pdf) or [editable Word](docs/PairGait-93-Access.docx). Describe the study, the users and how you will protect the data. Send completed forms privately. Never post contact details, samples, individual scores or access links in issues or pull requests.

<!-- ACCESS_START -->
**Private application contact** · zhiyang1016@stu.xmu.edu.cn.  
**Google Drive** · Restricted access. https://drive.google.com/drive/folders/1BJgcBIVWltE0ztSqxs_-s0DNncQtnZBY?usp=sharing.
<!-- ACCESS_END -->

Approval is required before access. A Google Drive request alone does not replace the application. See the [data card](docs/DATA.md) for file formats, processing, privacy and limitations.

## Reproduce the study

| I want to… | Start here | Requires |
|:--|:--|:--|
| Understand the mechanism | `python analyze.py --demo` | NumPy |
| Analyze my own rankings | [rma.py](rma.py) | Aligned scores and labels |
| Replay Tables III, IV and the uniform reference in XI | [Frozen scores](docs/REPRODUCE.md#1-replay-the-reference-scores) | Approved archive, CPU |
| Train the five matchers and score all seeds | [Training guide](docs/REPRODUCE.md#2-train-and-evaluate) | Approved archive, PyTorch |
| Use the paired crops with OpenGait | [Local export](docs/REPRODUCE.md#3-optional-opengait-layout) | Approved archive |

The release focuses on the **PairGait-93 first/last-window study**. The separate center-window benchmark, public-benchmark training runs and external teacher checkpoints are outside this package.

## Credits and use

The code builds on [OpenGait](https://github.com/ShiqiYu/OpenGait) and [EventGait](https://github.com/QUEAHREN/EventGait). The video control uses [Super SloMo](https://doi.org/10.1109/CVPR.2018.00938) and [v2e](https://github.com/SensorsINI/v2e). See [NOTICE](NOTICE) for scope and attribution.

The code is distributed under [Apache-2.0](LICENSE). Data access is governed separately. When using this work, please credit **PairGait-93** and the manuscript *Why Fusion Can Succeed When Both Matchers Fail in RGB–Event Gait Recognition*. Bibliographic details will be added once available.
