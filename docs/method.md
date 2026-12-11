# SGM3R (Full SE(3) Correction & Retroaction)

RGB is sampled with stride 2 and truncated to the requested cap. The Periodic Mapping & Relocalization Schedule uses $T_{\text{map}}=8$ and $T_{\text{query}}=4$ model inputs, with the query interval taking effect after the first successful localization.

1. Encode Point3R inputs in batches of up to 100 frames, then run the recurrent decoder and Spatial Memory Proximity Fusion in frame order. Every eighth input starting at frame 0 supplies a keyframe for causal SfM. Pairwise SIFT matches can be cached ahead of time. A physical prefix database restricts mapping to arrived keyframes and their pairs.
2. Admit a map only after checking reconstruction geometry. Estimate and freeze the P_depth scale from multiview track observations and Point3R local depth. Mapping after initialization uses the frozen reference rather than corrected branch predictions.
3. Attempt localization on the first input after map and scale readiness. Retry every eight inputs until first success, then query every four inputs. Each query uses a map whose latest input precedes the query.
4. A successful PnP places the current local point map in the frozen reference coordinate system. Post-Fusion Memory Slot SE(3) Alignment applies the full relative transform to the pointer positions written by this input and to its image patch coordinates used by the next decoder call.
5. Incremental Causal-Anchor SE(3) Retroaction records the first accepted sparse pose of each anchor. When causal SfM revises a pose, propagate the relative revision from the preceding sparse snapshot to pointers owned by that anchor.
6. Seal global point maps before evaluating. Use Slot3R size 512, center crop 224, ICP threshold 0.1, at most 999,999 paired points, and seed 0. Report the arithmetic mean across sequences.

The bundled CUDA extension includes the Slot3R fused RoPE3D kernel from commit `0046ebae9bcf4235f1316c6648e7096ab7790b2b`. Default prediction requires this extension and uses FP32 weights and inputs with TF32 enabled for CUDA matmul and cuDNN. Set `POINT3R_DISABLE_FUSED_ROPE3D=1` to select the PyTorch RoPE3D backend explicitly. The fixed-rate query path reuses a CPU SIFT worker, with a fresh temporary SQLite database for each image. If the worker exits or times out, the query falls back to the single-image subprocess. Earlier archived runs used mapping and query intervals of four inputs. Their stored scores are historical results rather than a prediction of bitwise equality across machines. COLMAP and GPU reductions may vary across executions.

The NeuralRGBD baseline templates set `"writeback_arm_min_inliers": 100`. Successful queries place the output before arming. The first accepted query with at least 100 inliers enables memory writeback for the remainder of the sequence and seeds anchor references from the current sparse snapshot. Subsequent snapshot changes apply incremental SE(3) revisions. Set the threshold to `0` to reproduce ungated results.

The baseline templates use FP32, `"memory_correction": "damped100"`, and `"depth_landmark_fallback": false`. They set `"schedule": "map8_query4"`, `"query_reference_limit": 8`, and `"audit_B": false`. The last option skips state cloning and hashing during pointer correction. Use `"memory_correction": "current"` for the Single-Frame Writeback (w/o Retroactive) variant. For the historical comparison with both intervals set to four, set `"schedule": "map4_query4"`, omit `query_reference_limit` to query all registered images, and set `"audit_B": true`. A 500-frame prediction run can be evaluated on its causal prefixes with `evaluate --budget 300`, `400`, and `500`.

## Terminology / 术语对照

| 中文 | English | Configuration reference |
| --- | --- | --- |
| 单帧刚体写回变体 | Single-Frame Writeback (w/o Retroactive) | `memory_correction: current` |
| 增量式因果锚点位姿回溯 | Incremental Causal-Anchor SE(3) Retroaction | Full-weight retroaction in `damped100` |
| 完整方法 SGM3R（全量刚体校正与增量回溯） | SGM3R (Full SE(3) Correction & Retroaction) | `memory_correction: damped100` |
| 空间记忆近邻特征融合 | Spatial Memory Proximity Fusion | Native Point3R memory update |
| 融合后受控记忆槽位刚体对齐 | Post-Fusion Memory Slot SE(3) Alignment | Successful-query writeback |
| 深度辅助重定位回退 | Depth-Assisted Relocalization Fallback | `depth_landmark_fallback` |
| 记忆指针尺度重标定 | Memory Pointer Scale Rescaling | `memory_correction: native_scale` |
| 自适应平移阻尼加权 | Adaptive Translation Damping | Continuous and Welsch ablation presets |
| 跨锚点陈旧指针剪枝 | Cross-Anchor Stale Pointer Pruning | `cross_anchor_pruning` |
| 融合前空间坐标预对齐 | Pre-Fusion Coordinate Alignment | `memory_correction: align_before_fuse` |
| 周期性因果建图与重定位调度（每 8 帧建图 / 每 4 帧查询） | Periodic Mapping & Relocalization Schedule ($T_{\text{map}}=8$, $T_{\text{query}}=4$) | `schedule: map8_query4` |
