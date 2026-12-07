# SGM3R map8/query4

RGB is sampled with stride 2 and truncated to the requested cap. Map cadence and query cadence count model inputs, not raw frame IDs.

1. Run the Point3R encoder and original recurrent memory operation for each input. Every eighth input starting at frame 0 supplies a keyframe for causal SfM. Pairwise SIFT matches can be cached ahead of time. A physical prefix database restricts mapping to arrived keyframes and their pairs.
2. Admit a map only after checking reconstruction geometry. Estimate and freeze the P_depth scale from multiview track observations and Point3R local depth. Mapping after initialization uses the frozen reference rather than corrected branch predictions.
3. Attempt localization on the first input after map and scale readiness. Retry every eight inputs until first success, then query every four inputs. Each query uses a map whose latest input precedes the query.
4. A successful PnP places the current local point map in the frozen reference coordinate system. Apply its relative transform only to the pointer positions actually written by this input. Features and other memory state follow the original Point3R update.
5. Seal global point maps before evaluating. Use Slot3R size 512, center crop 224, ICP threshold 0.1, at most 999,999 paired points, and seed 0. Report the arithmetic mean across sequences.

The CUDA 2D RoPE extension and native 3D RoPE match the historical SGM3R runs. The fixed-rate query path reuses a CPU SIFT worker, with a fresh temporary SQLite database for each image. If the worker exits or times out, the query falls back to the single-image subprocess. Earlier archived runs used map4/query4. Their stored scores are historical results rather than a prediction of bitwise equality across machines. COLMAP and GPU reductions may vary across executions.

The baseline templates set `"schedule": "map8_query4"`, `"query_reference_limit": 8`, and `"audit_B": false`. The last option skips state cloning and hashing during pointer correction. For a map4/query4 comparison, set `"schedule": "map4_query4"`, omit `query_reference_limit` to query all registered images, and set `"audit_B": true`. A 500-frame prediction run can be evaluated on its causal prefixes with `evaluate --budget 300`, `400`, and `500`.
