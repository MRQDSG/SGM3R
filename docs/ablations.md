# Configuration and ablations

Start from a published template and use a separate output directory for each setting. Change one option at a time when measuring its effect.

| Setting | Configuration | Effect |
|---|---|---|
| Mapping cadence | `schedule` or `keyframe_interval` | `map8_query4` schedules map updates every eight model inputs. `map4_query4` schedules them every four. An explicit `keyframe_interval` overrides the mapping cadence. |
| Query cadence | `query_interval` | Overrides the fixed query period after the first successful localization. The default period for both fixed schedules is four inputs. |
| Reference budget | `query_reference_limit` | Tries the most recent registered images first and extends to the remaining images on failure. Omit the limit to query the full map directly. |
| PnP inlier threshold | `pnp_max_error` | Sets the reprojection threshold in pixels. Use 12 pixels for the archived NeuralRGBD scores in the README. |
| Writeback state audit | `audit_B` | Enables the full state-cloning and hashing checks around rigid pointer correction. |

## Experimental options

- `"b_holdout": "reserve"` reserves eligible spatially distributed 2D–3D matches from the pose fit. Single-Frame Writeback still runs when the query succeeds.
- `"b_holdout": "selective"` uses reserved matches to assess rigid writeback before the memory update.
- `"local_extension": true` enables local map extension during concurrent registration and query stalls.

The baseline templates leave these experimental options off. The README reports separate scores for the full SGM3R method and the Single-Frame Writeback (w/o Retroactive) variant.

## Historical pointer correction

For the NeuralRGBD pilot, use the 400-frame, 6 px template with `grey_white_room` and `whiteroom`. Keep the map and query options identical across runs and choose a fresh `output_root` for each `memory_correction` setting.

| `memory_correction` | Update after a causal observation |
| --- | --- |
| `output_only` | Place the current point map on a successful query. |
| `current` | Also apply Post-Fusion Memory Slot SE(3) Alignment to the pointers written by that frame. Use this setting for the Single-Frame Writeback (w/o Retroactive). |
| `current_aligned` | Apply the same rigid writeback transform to the latest image patch coordinates used by the next decoder call. |
| `retroactive_se3` | Use `current_aligned` and reproject historical pointer and image patch coordinates when the sparse map publishes revised anchor poses. |
| `native_scale` | Estimate the native-to-sparse depth ratio from successful PnP correspondences, express sparse camera translations in memory units, and reproject historical addresses. Export predictions in the fixed sparse reference gauge. |

Memory Pointer Scale Rescaling uses the median log depth ratio over distinct positive-depth inlier pixels. It starts from the first supported estimate and applies an exponential moving average with weight 0.15 on subsequent estimates. A scale observation at frame `t` affects the memory read and export from frame `t+1`. Anchor-local offsets and features stay in native units.

In the retrospective mode, ordinary writes belong to the most recent scheduled keyframe. A pose-corrected write is already in the sparse map's reference frame and uses the latest registered keyframe of that snapshot. Overwrites replace the pointer's source anchor and local coordinates. A map published at frame `t` can affect decoder inputs from frame `t+1` onward. The prediction directory records each publication and the number of pointers it reprojected in `memory_reprojections.json`.

Score both causal prefixes from each 400-frame run.

```bash
point3r-sfm evaluate --run /path/to/run --budget 300 --native-diagnostics
point3r-sfm evaluate --run /path/to/run --budget 400 --native-diagnostics
```

The optional diagnostic fits one similarity transform using the pixel-aligned point maps at frame zero. `native_diagnostics.json` reports the mean 3D error in millimeters for every frame whose exported point map came from the decoder, with query attempts and time since the last successful query marked. For a paired comparison, verify that input hashes, frame-zero output hashes, and query poses and inliers agree across settings. Select the common frames after a successful query and before the next query to measure the effect on ordinary inference.

## Damped writeback

The `damped025` and `damped050` settings interpolate the memory pose along SE(3) with weights 0.25 and 0.5. The `damped_rotation` setting uses the full PnP rotation and moves the camera center one quarter of the way toward PnP. All three apply the resulting transform to the current written pointer addresses and image patch coordinates. Query outputs use the full PnP pose.

These settings record the first published sparse pose of each anchor as the reference for subsequent bundle-adjustment increments. Future publications propagate the relative pose revision to the existing memory anchor pose. The full SGM3R method (`damped100`) uses full query writeback with this same incremental propagation policy.

`configs/sgm3r_nrgbd_damped_continuous_400.json` sets full rotation and Adaptive Translation Damping with a translation weight of 0.25 + 0.75 r²/(r² + τ²). The residual is the norm of the change in the PnP-to-native camera-center offset since the previous successful query, divided by the current frame's median positive local depth. The first success, or a frame without valid positive depth, uses weight 0.25. The fixed τ = 0.03131442385038588 is the geometric mean of the two scene medians from the archived full-rotation, quarter-translation runs. Those medians are 0.0364327881 for `whiteroom` and 0.0269151276 for `grey_white_room`. The comparison uses the same sealed sparse snapshots and PnP queries as the fixed-weight controls.

At 400 frames, the continuous setting measured 138.03 mm Acc, 18.59 mm Comp, and 376.11 mm mean native point-map error between successful queries in `whiteroom`. The corresponding `grey_white_room` values were 209.15, 33.07, and 403.85 mm. Mean and median applied weights were 0.660 and 0.644 in `whiteroom` and 0.609 and 0.586 in `grey_white_room`. The preset remains an ablation because the best fixed-weight results had lower Acc on both scenes.

`configs/sgm3r_nrgbd_damped_welsch_400.json` uses 0.25 + 0.75 exp(−r²/(2τ²)) for translation writeback. It reuses the same incremental residual, τ, startup behavior, full rotation, and sparse replay protocol as the increasing-weight preset.

At 400 frames, Welsch yielded Acc/Comp of 141.77/14.44 mm in `whiteroom` and 274.48/46.43 mm in `grey_white_room`. The means of 208.13/30.44 mm missed the prespecified two-scene criterion. The mean translation weights were 0.617 and 0.692, respectively. The archived absolute log step-length ratio had overlapping interquartile ranges of 0.228–0.963 and 0.289–0.809, respectively.

## Nine-scene fixed-weight comparison

The full SGM3R method preset is `configs/sgm3r_nrgbd_incremental_400.json`. It runs the FP32 CLI path with Post-Fusion Memory Slot SE(3) Alignment and Incremental Causal-Anchor SE(3) Retroaction. The first sparse pose of each anchor establishes its reference; later causal sparse snapshots propagate their relative revisions. Query outputs use the full PnP pose. The preset disables Depth-Assisted Relocalization Fallback, local extension, holdout gating, and Cross-Anchor Stale Pointer Pruning.

Score the 300- and 400-frame prefixes of the same sealed predictions for `output_only`, the Single-Frame Writeback (w/o Retroactive), `damped100`, and `damped_rotation`. Reuse the accepted sparse snapshots and PnP results from the causal 400-frame, 6 px study. Compare the frame hashes and query results across arms before using the scores. A sequence with fewer than 300 available model inputs contributes all of its available inputs at both caps.

Record average Point3R and memory update durations for new replays, the cost of reading the sparse snapshots during replay, and the original causal SfM and query durations from the archive. Run component durations and archived mapping or query durations describe different executions. Concurrent replay wall times are unsuitable for standalone throughput comparisons. Leave historical component timings blank where only total frame times were recorded.

The nine-scene 300-frame Acc/Comp means for output only, Single-Frame Writeback, SGM3R, and quarter-translation incremental writeback were 124.19/24.25, 85.17/19.29, 86.44/19.83, and 92.14/18.22 mm, respectively. At 400 frames the means were 155.57/39.08, 101.24/27.72, 103.27/28.11, and 114.09/26.15 mm. At the 400-frame cap, SGM3R beat quarter-translation on Acc in seven scenes, tied in one, and lost in `whiteroom`. The Single-Frame Writeback arm had the lowest mean Acc at both caps.

## Cross-Anchor Stale Pointer Pruning

Set `"cross_anchor_pruning": true` with `"memory_correction": "damped100"`. Use the three pilot scenes `staircase`, `grey_white_room`, and `whiteroom` and score both prefixes from 400-frame causal runs. Reuse the sealed sparse replay for the paired baseline. Query frame exports use the full PnP pose.

The radius is the exact threshold passed to the existing Point3R write observer. In model coordinates it is the Euclidean diagonal of the joint axis-aligned bounding box of the stored addresses and incoming patch centers, divided by 20, evaluated before native writes and relocation. The cleanup searches from actually displaced addresses after query writeback and incremental bundle adjustment. It retains newer anchors first, and deletes a collision only when the other pointer's anchor and source frame are both older. Pointer features are retained verbatim for surviving entries. Pruning reindexes the memory, anchor metadata and write records together.

`pruning_events.json` records the radius, relocated pointer count, bank size before pruning, removals and synchronized pruning duration per event. The removal rate divides summed removals by summed bank sizes over those events. The per-frame overhead divides the summed pruning duration by all frames in the evaluated prefix.

The fixed-radius pilot failed the expansion criterion. At 400 frames, the three-scene mean Acc/Comp was 304.21/91.21 mm with pruning, compared with 159.25/32.07 mm for SGM3R and 156.62/31.28 mm for Single-Frame Writeback. Staircase Acc worsened from 142.13 to 446.68 mm. All three paired runs matched the full SGM3R method output and native point-map hashes through the frame of the first removal.

## Pre-Fusion Coordinate Alignment

Set `"memory_correction": "align_before_fuse"` on the 400-frame template for `staircase`, `grey_white_room`, and `whiteroom`. Reuse the sealed causal sparse replay and evaluate both the 300-frame prefix and the full run. On a successful query, apply the rigid writeback transform to the candidate patch centers before Point3R computes its distance threshold and nearest neighbors. The stock token encoder, reduction and append operations are used with those addresses. The previous-frame image coordinates follow the Single-Frame Writeback variant. Query exports use full PnP; queries that fail use the stock write path.

`alignment_events.json` records synchronized candidate transform time. Sum those durations and divide by the number of input frames for the per-frame transform cost. The runtime of the full native fusion can vary with the pointer count and the selected slots.

The nine-scene archive contains 715 actual PnP attempts. Of the 164 failures, 63 had fewer than 30 2D–3D matches, 100 had fewer than 30 inliers, and one failed the minimum inlier fraction. Frames awaiting map and scale initialization are counted separately. In `complete_kitchen`, the first reference was published at input 152 and all 31 attempts failed, so query-driven writeback was never applied.

Pre-Fusion Coordinate Alignment achieved three-scene mean Acc/Comp of 127.46/21.88 mm at 300 frames and 189.98/42.13 mm at 400 frames. The corresponding Single-Frame Writeback values were 109.92/15.73 and 156.62/31.28 mm. The 400-frame `whiteroom` Acc improved from 147.63 to 119.15 mm while its no-query point-map error rose from 381.65 to 434.06 mm. The three-scene results did not support expanding this variant to nine scenes.

## Depth-Assisted Relocalization Fallback

`configs/sgm3r_nrgbd_depth_lift_400.json` enables a read-only auxiliary layer for Single-Frame Writeback. Record local Point3R points and confidence at sampled SIFT pixels on arriving mapping frames. For registered keyframes, use the median camera-depth ratio of their existing triangulated landmarks when at least 30 observations are available. Otherwise use the inverse of the frozen sparse-to-Point3R scale. Auxiliary candidates are unmatched-to-3D SIFT entries with valid positive local depth and confidence at least the frame median.

Run the existing sparse query first. Only after it fails, add auxiliary matches with the same descriptor matcher and reuse the existing PnP reprojection and support thresholds. Auxiliary geometry comes from registered images available in the query snapshot. The layer is query-only and does not enter bundle adjustment. The paired pilot holds the original query frames and sparse snapshots fixed so recovered queries can be compared directly. A recovery can change later recurrent predictions even when later archived PnP poses agree exactly.

The four failure-scene pilot recovered five of 164 failed queries. Staircase recovered four and thin geometry recovered one. Complete kitchen and kitchen reproduced their baseline point-map hashes throughout. Substituting the four pilot scores into the nine-scene baseline changed mean Acc/Comp from 101.24/27.72 to 102.80/29.17 mm. This query-only preset remains experimental.
