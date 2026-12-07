# Configuration and ablations

Start from a published template and use a separate output directory for each setting. Change one option at a time when measuring its effect.

| Setting | Configuration | Effect |
|---|---|---|
| Mapping cadence | `schedule` or `keyframe_interval` | `map8_query4` schedules map updates every eight model inputs. `map4_query4` schedules them every four. An explicit `keyframe_interval` overrides the mapping cadence. |
| Query cadence | `query_interval` | Overrides the fixed query period after the first successful localization. The default period for both fixed schedules is four inputs. |
| Reference budget | `query_reference_limit` | Tries the most recent registered images first and extends to the remaining images on failure. Omit the limit to query the full map directly. |
| PnP inlier threshold | `pnp_max_error` | Sets the reprojection threshold in pixels. Use 12 pixels for the archived NeuralRGBD scores in the README. |
| B state audit | `audit_B` | Enables the full state-cloning and hashing checks around rigid pointer correction. |

## Experimental options

- `"b_holdout": "reserve"` reserves eligible spatially distributed 2D–3D matches from the pose fit. Rigid B still runs when the query succeeds.
- `"b_holdout": "selective"` uses reserved matches to assess rigid writeback before the memory update.
- `"local_extension": true` enables local map extension during concurrent registration and query stalls.

The supplied templates leave these experimental options off. The scores in the README use the standard rigid B path.
