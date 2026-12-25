# Benchmark report — reproducible synthetic fixture

## Run and scope

- 300 decoded frames (30 seconds at 10 FPS); 320×192 RGB.
- Two persistent semantic object slots; 600 object records.
- 2,154 raw synthetic force samples; injected occlusion 13.2–14.3 s; injected force dropout 15.0–15.55 s.
- CPU reference color backend, not Grounding DINO, SAM 2, CoTracker, MediaPipe or Qwen.
- All 16 automated tests passed. Independent canonical episode validation passed.
- Measured vision stage wall time: 6.60 s on this executor (not a deployed GPU benchmark).

## Measured results

| Metric | Result |
|---|---:|
| Detection precision @ mask IoU ≥ 0.5 | 1.000 |
| Detection recall @ mask IoU ≥ 0.5 | 1.000 |
| Mask mIoU (nonempty union) | 0.962 |
| Visible tracking coverage | 1.000 |
| Object centroid RMSE | 0.394 px |
| Point-displacement RMSE (proxy) | 0.731 px |
| Hand proxy center RMSE | 1.783 px |
| Hand center PCK @ 10 px | 1.000 |
| Contact frame F1 (fused evidence) | 0.986 |
| Contact frame F1 (visual only) | 0.902 |
| Action frame accuracy | 0.893 |
| Mean action temporal IoU | 0.733 |
| Action event F1 @ temporal IoU 0.5 | 0.750 |
| Tactile coverage | 98.0% |
| Nearest valid input sample p95 | 6.97 ms |
| Robot proxy valid frame coverage | 100.0% |

No mAP, standard IDF1/HOTA, 3D MPJPE, physical grasp success or model-specific performance is claimed. Detection is mask-slot precision/recall, not a real open-vocabulary detector benchmark. Hand metric is not 21-joint accuracy.

## Ablation 1: mask recovery and propagation

Every-frame baseline mIoU 0.962 vs redetection every 15 frames, translating masks with independently tracked points between seeds: 0.956. The latter includes on-demand color recovery when patch consistency fails. This compares two reference algorithms, not SAM 2 configurations. Object masks were explicitly unavailable during the occlusion; motion labels also became unknown for a short period.

## Ablation 2: clock calibration perturbation

| Error added to offset (s) | Contact F1 | Valid tactile fraction |
|---:|---:|---:|
| -0.50 | 0.950 | 0.970 |
| -0.25 | 0.971 | 0.980 |
| +0.00 | 0.986 | 0.980 |
| +0.25 | 0.993 | 0.980 |
| +0.50 | 0.979 | 0.973 |


The +0.25 s case partly compensates for debounce delay on this fixture. Do not infer clock accuracy from the maximum contact F1; independently calibrate the clocks.

## Ablation 3: constrained Cartesian proxy

Inject a single hand displacement of twice image width at frame 150, compare naive mapping to bounded workspace/speed mapping.

| Method | Workspace violation frames | Speed violation steps | Maximum speed (m/s) |
|---|---:|---:|---:|
| naive | 1 | 2 | 11.556 |
| constrained | 0 | 0 | 0.180 |


This is a kinematic stress test, not robot simulation. It proves that the implemented numerical constraints hold for this injected example, not that a grasp is feasible.

## Failure analysis and next experiment

During occlusion, the reference tracker loses the cup, and motion labels explicitly become unknown. Some boundaries lag due to smoothing/contact debounce. The fixture is hand-engineered with high-contrast colored regions, so a high score is not evidence of generalization. A first pass of the distractor color threshold included the table background and yielded mIoU 0.464; narrowing the reference threshold corrected the fixture error. Treat this as a debugging example rather than held-out improvement.

Next: use authorized real egocentric footage, annotated held-out clips, compare SAM 2 periodic prompting against uninterrupted propagation, evaluate CoTracker point visibility against tracked landmarks, assess true contact with independent sensor triggers, and evaluate retargeted trajectories against a real calibrated simulator.

The browser executable was unavailable in the build environment. The offline HTML's embedded video bytes and 300 JSON records were verified, JavaScript syntax checked, and seek/step behavior smoke-tested with a mock DOM. Actual browser visual layout and playback were not verified here.
