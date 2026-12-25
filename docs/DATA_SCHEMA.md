# Canonical episode data contract (v1.0)

## Time and coordinates

The first decoded video presentation timestamp (PTS) is time zero. `timestamp_s` is relative seconds, strictly increasing. Frame index is zero-based. Original first PTS is in metadata. Output MP4s are constant-rate review proxies at nominal FPS; for variable-frame-rate input use timestamps.parquet to associate each decoded frame with source time, not MP4 playback seconds. Input videos are scaled to the configured decoded resolution. Image coordinates are pixel coordinates in this scaled frame, top-left origin; right/down positive. All bounding boxes are [xmin,ymin,xmax_exclusive,ymax_exclusive]. IDs are configured persistent semantic slots (one instance each), not general multi-object identity association.

## Tables and arrays

| Path | Grain | Fields and types |
|---|---|---|
| observations/timestamps.parquet | frame | frame int, timestamp_s seconds float, review_video_time_s seconds float |
| observations/object_tracks.parquet | frame × object_id | frame,time,id,label,visible bool, x,y centroid px, bbox nullable 4 integers, area px, mask_score nullable, mask_source, recovery bool, point_x/y px, point_score nullable, point_source |
| observations/object_masks/object_ID.npz | frame × height × width | mask bool, timestamps float vector |
| observations/hand_pose.parquet | frame | visible, x/y hand center or palm px, tip_x/y proxy/mean fingertips px, bbox, landmarks nullable list of [x,y,z] image-relative triplets, confidence nullable, pose_source |
| observations/tactile.csv | frame | timestamp_s, force normalized scalar or null, valid bool, nearest_error_s distance to nearest corrected raw sample, contact true/false/null |
| annotations/interactions.json | frame | associated_object_id nullable nearest candidate within radius, target_object_id, distance_px nullable, visual_contact_candidate, contact nullable, evidence, object and hand speed px/s nullable, action |
| annotations/actions.json | event | start/end seconds, action, object, frame_start, frame_end_exclusive, source |
| robot/end_effector_pose.parquet | frame | timestamp_s, valid bool, workspace_or_speed_limited bool, x/y/z_m, gripper_m (proxy state) |
| robot/actions.parquet | frame | valid, target_x/y/z_m, target_gripper_m, delta_x/y/z_m (missing initially or across invalidity), action_type |
| annotations/quality_report.json | episode | coverage and integrity counters, GT metrics or null, ablations, review status |
| metadata.json | episode | task, origin, shape, FPS, PTS basis, calibration status, coordinate frames, model/evidence provenance |

Nonfinite unavailable numeric values are null/NaN in Parquet/CSV, null in JSON. A hidden object has visible=false, empty mask, bbox=null and centroid NaN. Point observations may remain available independently in the foundation adapter, and should not be interpreted as mask visibility. Hand landmarks from the CPU proxy are null: the region center is not an anatomical joint. MediaPipe z is normalized image-relative, not metric depth. Raw detector scores and color confidence are not calibrated probabilities; SAM propagation has no invented detection confidence. CoTracker visibility may be boolean depending on version.

## Tactile input CSV

Required header: `timestamp_s,force`. Samples must be finite, strictly increasing, and at least two. The corrected time is `(timestamp_s - clock_offset_s)/clock_scale`. The offset must include conversion to clip-relative time. Native sensors may require preprocessing and calibrated units. A frame is invalid if outside sample support or its bracketing gap exceeds max_gap_s (exact sample timestamps are allowed). No interpolation over unsupported gaps. Contact hysteresis uses separate on/off thresholds and debounce in frames; unavailable samples emit null and retain the last state internally until new evidence arrives.

## Labels

`idle`, `reach`, `grasp`, `lift_and_move`, `hold`, `release`, `unknown`. The final event end is the last PTS + median frame interval. Contact candidates based only on vision are weak evidence; VLM output is an unapproved proposal. `review_required: true` and `training_ready: false` are intentional.

## Ground truth adapter contract

For evaluation, provide an NPZ with `masks` bool shape [T,K,H,W] in configured object order, `timestamps` strictly increasing relative seconds, `hand_xy` [T,2] independently labeled hand center, `contact` bool [T]. The bundled fixture additionally has `hand_masks`. Action labels can be provided as JSON `{"events":[{"start":0.0,"end":1.0,"action":"idle","object":"cup"}]}`. Clip and resize truth to match the decoded input, and ensure its timestamps correspond to PTS, not nominal FPS. No truth supplied = no accuracy metric; coverage does not imply accuracy.

## LeRobot boundary

This canonical schema is not asserted to be native LeRobot format. The optional official SDK bridge creates feature definitions, adds frames and finalizes locally, with roundtrip length check; it requires valid rows and an integer-FPS constant time base. It uses a synthetic Cartesian proxy feature as both state and target, not measured robot state. Never label this export as compatible with a specific robot, GR00T, pi, or physical deployment until appropriate action, calibration, proprioception and verification are added.
