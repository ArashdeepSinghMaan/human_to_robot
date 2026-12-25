# Real-data and GPU integration

These optional integrations are included as lazy-import adapters. Their Python source has been compiled, but checkpoints, ROS and the native SDK were unavailable in the execution environment, so no end-to-end claims are made. Verify installed versions and dependencies before relying on them. Start with a 10–15 s clip at 480 px and short model windows on an RTX 4060 8 GB. Model memory depends on framework, resolution and device; GPU feasibility is not guaranteed. Run components sequentially. Avoid concurrent loading of SAM, CoTracker and Qwen.

## 1. Obtain footage through the official dataset channels

Do not redistribute datasets without their license. Public datasets have different schema, authentication/access and annotation formats:

| Dataset | Target use | Input adapter step |
|---|---|---|
| Ego4D | Real egocentric activities | Choose a licensed local clip; use clip adapter or provided local video |
| HOI4D | 3D hand-object, motion | Translate RGB and annotations to clip-relative time; normalize mask IDs |
| Assembly101 | Fine action segments | Map official action intervals/labels to canonical events |
| DexYCB | Hand and object pose | Align RGB stream; convert coordinate frames and GT confidence |
| ContactPose | Hand-object grasp/contact | Map object/hand contact labels and pose explicitly; it is not tactile time-series |

Official access: [Ego4D](https://ego4d-data.org/), [HOI4D](https://hoi4d.github.io/), [Assembly101](https://assembly101.github.io/), [DexYCB](https://dex-ycb.github.io/), [ContactPose](https://contactpose.cc.gatech.edu/). No actual datasets were fetched or bundled. The included generic local clip adapter is not five fully implemented dataset-specific annotation loaders.

```bash
python -m h2r.cli extract-clip --video /path/to/authorized_video.mp4 \
  --start 3 --duration 15 --output data/clip.mp4
```

Rebase any tactile and action annotations to the same selected clip. Supply independently normalized ground truth as described in DATA_SCHEMA.md.

## 2. GPU environment

Recommended Linux/WSL2 environment. Install PyTorch and torchvision using the current official CUDA wheel selector at [pytorch.org](https://pytorch.org/get-started/locally/). Then:

```bash
python -m pip install -r requirements.txt
python -m pip install "transformers>=4.57,<5" accelerate mediapipe huggingface_hub
git clone https://github.com/facebookresearch/sam2.git vendor/sam2
python -m pip install -e vendor/sam2
# Download SAM 2.1 tiny checkpoint via the official SAM2 checkpoint instructions.
# Put the file here (or edit configs/foundation.json):
mkdir -p checkpoints
# checkpoints/sam2.1_hiera_tiny.pt
# Also obtain the official Hand Landmarker .task model and place at:
# checkpoints/hand_landmarker.task
```

The DINO checkpoint is retrieved by Hugging Face when the model is first invoked; CoTracker3 is retrieved from its trusted official Torch Hub repository. Review remote source and pin vetted revisions before production. For restricted networks, pre-download the authorized checkpoints and model caches and use paths in config. See the official [Grounding DINO processor](https://huggingface.co/docs/transformers/model_doc/grounding-dino), [SAM 2 repository](https://github.com/facebookresearch/sam2), [CoTracker repository](https://github.com/facebookresearch/co-tracker), [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python).   

## 3. Run the vision backbone

Edit `configs/foundation.json`:
- Select prompt labels and one target ID.
- Set model paths and device; lower max_width, max_frames and redetect_every for constrained memory. Set CoTracker chunk size smaller if necessary.
- Set tactile clock parameters following an independent synchronization procedure.
- Robot proxy is disabled by default. Do not enable it for uncalibrated camera footage.

```bash
python -m h2r.cli run --video data/clip.mp4 \
  --config configs/foundation.json --output runs/clip01
python -m h2r.cli validate runs/clip01
```

Add `--tactile data/force.csv` if actual aligned force data is provided. Use `--ground-truth normalized.npz --gt-actions actions.json` when independently annotated. The DINO adapter runs one configured prompt at a time and takes its highest scoring box. SAM chunking keeps memory bounded, but re-seeding can cause ID swaps across multiple instances of a class. CoTracker query points are selected from each visible mask per chunk; do not treat reseeding as identical physical points across clips. MediaPipe processes one detected hand, no handedness continuity. A multi-hand or multi-instance system requires proper association and benchmarks.

## 4. VLM proposals

```bash
python -m h2r.cli vlm runs/clip01 --model Qwen/Qwen2.5-VL-3B-Instruct --device cuda
```

This is a separate sequential process, after the vision models have been unloaded. It writes annotations/vlm_proposals.json and does not replace original rule-derived events. Model uses FP16 on CUDA; on an 8GB card, reduce visual resolution or use a supported quantization configuration if required; quantization is not implemented here. Review [Qwen2.5-VL model documentation](https://huggingface.co/docs/transformers/model_doc/qwen2_5_vl) and verify the exact installed processor interface.

## 5. ROS 2 scalar tactile

From a sourced ROS 2 environment with the bag and message type support installed:

```bash
python -m h2r.ros2_adapter /path/to/bag --topic /tactile/force \
  --field data --clock bag --storage-id sqlite3 --output data/force.csv
```

For an actual stamped message pass --clock header and the dotted scalar field, e.g. wrench.force.z, and for MCAP use --storage-id mcap. Convert clock offset and scale so the CSV maps into relative video PTS. It does not interpret optical tactile images or infer calibration.

## 6. Local native LeRobot format experiment

In a separate environment, install the current LeRobot SDK based on its [dataset API docs](https://huggingface.co/docs/lerobot/en/api/datasets) and this project's core requirements. The adapter assumes the v3-style create/add_frame/save_episode/finalize interface. Native export is explicit and proxy-only:

```bash
python -m h2r.cli export-lerobot runs/demo/episode_0001 \
  --output runs/lerobot_proxy --repo-id local/h2r-proxy --allow-proxy
```

The SDK adapter rejects invalid proxy rows or nonconstant integer-FPS times rather than silently dropping/resampling frames. It saves locally and checks SDK readback length. It does not push to Hugging Face. For training, substitute measured robot proprioception, action fields/units appropriate to your controlled robot, and add simulation/hardware review. Real foundation config has robot disabled so native export should be rejected until real calibration is available.

## Further work

Benchmark foundation stages on independently annotated clips including occlusions, object reappearance, camera motion, differing lighting, and hand/objects with overlapping color. Add multi-instance association and tracking IDF1/HOTA; add 3D hand pose with calibrated depth; validate Grasp/Release event boundaries against independent sensor time; add a calibrated robot kinematic/simulator adapter and benchmark task success. Treat native GR00T/π formats as separate tasks, not equivalent to LeRobot.

