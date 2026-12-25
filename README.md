# Human-to-Robot Demonstration Understanding & Data Engine

**An integrated, reproducible research prototype for visual perception, multimodal temporal alignment, manipulation understanding and robot-data preparation.**

The project includes an offline 30-second tabletop manipulation fixture and a working CPU pipeline. It is designed for incremental replacement of each baseline component with a foundation model. The CPU fixture is synthetic, not egocentric footage of a real human; the foundation-model and robot SDK adapters are implementation starting points, not benchmarked integrations.

## Start here

1. Extract the ZIP.
2. Open `runs/demo/episode_0001/review.html` in a modern browser (no server or Internet needed). Scrub the annotated video, inspect the current observation, click action segments, and inspect validation and ablation results.
3. From this project directory, run:

```bash
# Ubuntu / Debian; Windows users can use WSL2
sudo apt install ffmpeg python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m h2r.cli demo --root runs/my_demo
python -m h2r.cli validate runs/my_demo/episode_0001
python -m unittest discover -s tests -v
```

Python 3.10+ and FFmpeg with libx264 are required. The supplied project was tested using Python 3.12, NumPy, SciPy, pandas, PyArrow, Pillow, FFmpeg. No GPU, API keys, or network are needed for the included sample once dependencies are installed. Use a **new** output directory for each run; the pipeline refuses to overwrite a populated episode. For shorter benchmark time use `--no-benchmark`. The editable installation is optional: `python -m pip install -e .` registers the `h2r` executable.

## What works now

| Module | Included and exercised | Optional extension |
|---|---|---|
| 1 — Segmentation | RGB color-seeded masks, persistent configured IDs, drift check and recovery | Grounding DINO prompt boxes + SAM 2.1 propagated masks |
| 2 — Tracking | Mask centroid + independent local normalized-cross-correlation patch tracking, visibility, reinitialization | CoTracker3 tracked query points |
| 3 — Hand/interaction | Hand-region proxy, target proximity, contact evidence, grasp/move/hold/release rules | MediaPipe 21 image landmarks |
| 4 — Synchronization | Affine clock correction, interpolation with gap bounds, missingness, hysteresis | ROS 2 scalar tactile bag adapter |
| 5 — Annotation | Evidence-derived timestamped action intervals and task text | Qwen2.5-VL local proposal with schema/label checks, human review |
| 6 — Robot data | Planar Cartesian target + aperture, workspace/speed limits, Parquet, episode validator, kinematic stress test | LeRobot native SDK adapter, explicitly proxy-only |

## System architecture

```mermaid
flowchart LR
 V[RGB video + presentation timestamps] --> S[Detection and segmentation]
 S --> T[Mask centroid and point tracker]
 V --> H[Hand pose or proxy]
 F[Timestamped tactile stream] --> A[Affine time alignment]
 T --> I[Hand-object association]
 H --> I
 A --> I
 I --> E[Temporal action evidence]
 E --> L[Optional VLM proposal + review]
 I --> R[Bounded planar retargeting]
 T --> X[Canonical episode]
 H --> X
 A --> X
 L --> X
 R --> X
 X --> Q[Quality checks and benchmarks]
 Q --> D[Offline review dashboard]
 Q --> O[Optional LeRobot SDK export]
```

### Important distinctions

- The sample masks and motion come from rendered images: predictions are computed from decoded video, not copied from ground truth. Ground truth is stored independently and used only for scoring.
- The sample contains a known RGB cue, single orange cup and green distractor, cyan hand-region proxy, a deliberate object occlusion and a missing tactile interval. It does not prove generalization to lighting changes, natural clutter, real hands, or moving egocentric cameras.
- Tactile is synthetic in arbitrary normalized force units, not measured Newtons. The clock offset and scale are known fixture parameters, not automatically estimated.
- `lift_and_move` is a task label for motion during contact. Monocular planar evidence does not prove lift height.
- Robot outputs are **proxy absolute Cartesian targets** (x, y, z, aperture), not demonstrated robot proprioception, joint angles, valid inverse kinematics, or safe hardware commands. No training readiness is claimed.
- The optional model/ROS/LeRobot code is not executed in the CPU environment. Install and verify it with your own licensed dataset/checkpoints and hardware before claiming model performance.

## Episode outputs

```text
runs/demo/
├── source/
│   ├── ego_rgb.mp4
│   ├── ground_truth.npz
│   ├── ground_truth_actions.json
│   ├── source.json
│   └── tactile.csv
├── episode_0001/
│   ├── metadata.json
│   ├── config.json
│   ├── review.html
│   ├── videos/{ego_rgb,annotated}.mp4
│   ├── observations/
│   │   ├── timestamps.parquet
│   │   ├── object_masks/object_001.npz
│   │   ├── object_masks/object_002.npz
│   │   ├── hand_region_proxy.npz
│   │   ├── object_tracks.parquet
│   │   ├── hand_pose.parquet
│   │   └── tactile.csv
│   ├── annotations/{actions,interactions,quality_report}.json
│   └── robot/{end_effector_pose,actions}.parquet
├── validation.json
└── test_results.txt
```

`source/` contains reference truth for evaluation, not model inputs. Read [the schema](docs/DATA_SCHEMA.md), [the engineering guide](docs/ENGINEERING_GUIDE.md), [GPU and real-data setup](docs/FOUNDATION_MODELS.md), and [benchmark results](docs/BENCHMARK.md).

## Inspect the data from Python

```python
import pandas as pd
import numpy as np
from pathlib import Path

p = Path("runs/demo/episode_0001")
tracks = pd.read_parquet(p / "observations/object_tracks.parquet")
print(tracks[tracks.object_id == 1].head())
tactile = pd.read_csv(p / "observations/tactile.csv")
print(tactile[tactile.valid == False])
masks = np.load(p / "observations/object_masks/object_001.npz")
print(masks["mask"].shape, masks["timestamps"][:5])
actions = pd.read_parquet(p / "robot/actions.parquet")
print(actions.head())
```

## Run on an authorized local video

Use the real-clip workflow in [docs/FOUNDATION_MODELS.md](docs/FOUNDATION_MODELS.md). A minimal command after installation:

```bash
python -m h2r.cli run --video data/my_clip.mp4 \
  --config configs/foundation.json --tactile data/force.csv \
  --output runs/real_clip
python -m h2r.cli validate runs/real_clip
```

If there is no tactile sensor, omit `--tactile`; contact candidates are then explicitly visual-only. If applying the CPU baseline to a different video, modify color specs and set origin to `user_supplied_video`; it is not open-vocabulary or a human hand model. For real robot data, keep robot retargeting disabled until a calibration and valid action schema exist.

## Repository layout

- `h2r/io.py` — presentation timestamps, decoding, video and data writers.
- `h2r/synthetic.py` — deterministic fixture, independent masks/contact/events.
- `h2r/vision.py` — masks, candidate selection, NCC tracking.
- `h2r/sync.py` — affine sensor clock and interpolation.
- `h2r/interactions.py` — associations, contact and action inference.
- `h2r/robot.py` — constrained proxy mapping and stress experiment.
- `h2r/models.py` — optional DINO, SAM 2, CoTracker, MediaPipe, Qwen.
- `h2r/export.py` — optional LeRobot native conversion with quality gates.
- `h2r/metrics.py` — independent evaluation against provided truth.
- `h2r/validate.py` — on-disk cross-file consistency validation.
- `h2r/report.py` — standalone linked review, actual measured values.
- `h2r/datasets.py`, `h2r/ros2_adapter.py` — optional local input conversion.
- `tests/test_core.py` — algorithm and delivered episode tests.

## Next milestone

Run a legally obtained 10–30 s clip from Ego4D/HOI4D or your own camera (with consent), annotate a small independent ground-truth holdout, and replace the CPU vision path with the foundation interface. Benchmark each stage and the end-to-end output before extending to 3D pose and robot simulation.
