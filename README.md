# SGM3R

**Sparse Geometry-Guided Memory Correction for Streaming 3D Reconstruction**

The full method, **SGM3R (Full SE(3) Correction & Retroaction)**, runs in FP32. It combines Spatial Memory Proximity Fusion, Post-Fusion Memory Slot SE(3) Alignment, and Incremental Causal-Anchor SE(3) Retroaction. The NeuralRGBD presets use a Periodic Mapping & Relocalization Schedule with $T_{\text{map}}=8$ and $T_{\text{query}}=4$ model inputs after the first successful localization. Queries start with the eight most recent registered images and expand on failure. Successful queries export the current point map at the full PnP pose, using a 6-pixel PnP reprojection threshold. The NeuralRGBD baseline enables writeback on the first accepted query with at least 100 inliers and keeps it enabled for the rest of the sequence. Depth-Assisted Relocalization Fallback is disabled.

| NeuralRGBD method, stride 2 | Frame cap | Query PnP threshold | Sequences | Acc ↓ (mm) | Comp ↓ (mm) | NC ↑ |
|---|---:|---:|---:|---:|---:|---:|
| SGM3R + arming (sealed replay) | 300 | 6 px | 9 | 86.620 | 19.750 | 0.609750 |
| SGM3R + arming (sealed replay) | 400 | 6 px | 9 | 103.453 | 28.034 | 0.614819 |
| SGM3R + arming (fresh mapping) | 500 | 6 px | 9 | 124.661 | 32.482 | 0.614690 |
| SGM3R + arming (sealed replay composite) | 500 | 6 px | 9 | 128.806 | 34.314 | 0.615637 |
| SGM3R (ungated) | 300 | 6 px | 9 | 86.438 | 19.827 | 0.607811 |
| SGM3R (ungated) | 400 | 6 px | 9 | 103.270 | 28.111 | 0.612879 |
| Single-Frame Writeback (w/o Retroactive) | 300 | 6 px | 9 | 85.173 | 19.289 | 0.608310 |
| Single-Frame Writeback (w/o Retroactive) | 400 | 6 px | 9 | 101.242 | 27.721 | 0.613700 |
| Single-Frame Writeback (w/o Retroactive) | 300 | 12 px | 9 | 85.799 | 19.555 | 0.607314 |
| Single-Frame Writeback (w/o Retroactive) | 400 | 12 px | 9 | 103.506 | 28.735 | 0.612265 |
| Single-Frame Writeback (w/o Retroactive) | 500 | 12 px | 9 | 131.596 | 34.141 | 0.609227 |

The 300- and 400-frame 6 px scores use paired predictions with the same sealed 400-frame geometry and query stream. The 300-frame scores use causal prefixes. The fresh 500-frame run rebuilds its causal maps and queries. Its streaming stage processed 4,158 sampled inputs at 2.27 FPS on an RTX 4090, including mapping, localization and prediction writes. The sealed 500-frame composite combines directly scored gate-affected scenes with ungated results for zero-delay scenes after bit-exact spot checks. The 12 px rows use prefixes of the archived 500-frame Single-Frame Writeback (w/o Retroactive) run. Select `"memory_correction": "current"` and `"writeback_arm_min_inliers": 0` to reproduce ungated Single-Frame Writeback (w/o Retroactive), and set `"pnp_max_error": 12.0` for the archived threshold. The 7Scenes template maps every eight inputs and queries every four inputs after the first success. The archived 7Scenes result of 76.243 mm Acc, 21.404 mm Comp, and 0.575169 NC used Single-Frame Writeback (w/o Retroactive) with mapping and query intervals of four inputs. [Method and configurations](docs/method.md) · [中英术语对照](docs/method.md#terminology--术语对照)

## Installation

The tested setup uses Linux, Python 3.10, PyTorch 2.1.2, a CUDA 12.1 toolkit, and one NVIDIA RTX 4090. Run from a cloned source checkout with an editable install.

```bash
git clone https://github.com/MRQDSG/SGM3R.git
cd SGM3R
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel ninja
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e .
(cd third_party/point3r/src/croco/models/curope && python setup.py build_ext --inplace)
```

SGM3R defaults to fused CUDA RoPE3D, FP32 inference with CUDA matmul and cuDNN TF32 enabled, and image encoding in batches of up to 100 frames. Build the CUDA extension above before running prediction. A final short batch uses the remaining frames. The recurrent decoder, causal SfM/PnP and memory correction still run in frame order. This protocol buffers up to 100 RGB inputs before decoding each batch. The archived scores above used the original PyTorch RoPE3D and single-frame encoding.

An independent 300-frame NeuralRGBD run with the new defaults scored **82.35 mm Acc / 17.26 mm Comp / 0.6107 NC**, with **14.13 model-forward FPS** and **4.36 prediction FPS** (including mapping, localization, retroaction and prediction writes). The nine-scene Point3R run using the same 100-frame encoding protocol scored **77.88 mm / 17.52 mm / 0.6409** and **15.05 model-forward FPS**. Both runs use 198 frames for the shorter `thin_geometry` sequence.

In a separate single-frame encoding run with fused RoPE3D, SGM3R measured **9.32 model-forward FPS** and **3.40 streaming FPS** on an RTX 4090 over 4,158 inputs from the nine NeuralRGBD sequences at the 500-frame cap. Forward FPS is the arithmetic mean of per-scene FPS, timed across synchronized image encoding and recurrent model steps. Streaming FPS divides the total input count by processing time and includes SfM, PnP, retroaction and prediction writes.

Download `point3r_512.pth` from the [Point3R project](https://github.com/YkiWu/Point3R). The expected SHA-256 is `5f5f0134aa9272c8ec6d387d43869e65d05c6743124f2b781787a83ee995d6e6`. Checkpoints and benchmark datasets are obtained separately.

## Reproduction

Copy a template and fill in `data_root`, `checkpoint`, and a new `output_root`. Omit `scenes` to use the benchmark's default scene list.

```bash
cp configs/sgm3r_nrgbd_300.json local.json
# Edit local.json, then:
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  point3r-sfm run --config local.json
```

Use [the 7Scenes template](configs/sgm3r_7scenes_300.json) for 7Scenes. The NeuralRGBD templates also expose 400 and 500 frame caps. The cap is applied after stride-2 sampling. Short sequences use their available frames.

- **NeuralRGBD** uses `<scene>/images/imgN.png`, `<scene>/depth/depthN.png`, and `<scene>/poses.txt` from the [official dataset](https://github.com/dazinovic/neural-rgbd-surface-reconstruction#dataset).
- **7Scenes** uses `<scene>/seq-NN/frame-XXXXXX.color.png`, `.depth.proj.png`, and `.pose.txt`, with the upstream scene split files. Generate RGB-aligned depth with [SimpleRecon preprocessing](https://github.com/nianticlabs/simplerecon/blob/main/data_scripts/7scenes_preprocessing.py) as specified by the [Slot3R evaluation guide](https://github.com/Westlake-AGI-Lab/Slot3R/blob/main/docs/eval.md).

The command builds the RGB feature cache, runs the causal SfM and Point3R pipeline, seals predictions, and scores with the Slot3R reconstruction evaluator. Read `metrics/n300/summary.json` and `metrics/n300/per_sequence.json`. The run directory also contains frame manifests, query and memory writeback event logs, and lossless point maps. For a small first run, set `"scenes": ["complete_kitchen"]` for NeuralRGBD or `"scenes": ["chess/seq-03"]` for 7Scenes.

The supplied configurations select `"schedule": "map8_query4"`, `"query_reference_limit": 8`, and `"audit_B": false`. See [third-party notices](THIRD_PARTY_NOTICES.md) for source attribution and licensing.

## Evaluation and ablations

```bash
point3r-sfm prepare --config local.json
point3r-sfm predict --run /path/to/new/run_500
point3r-sfm evaluate --run /path/to/new/run_500 --budget 300
point3r-sfm evaluate --run /path/to/new/run_500 --budget 400
point3r-sfm evaluate --run /path/to/new/run_500 --budget 500
```

Use the 500-frame template with these commands to score the three causal prefixes. The evaluator reports sequence-averaged Acc, Comp, and NC. See [the method protocol](docs/method.md) for scoring settings and [the ablation guide](docs/ablations.md) for experimental controls.

## Acknowledgments

SGM3R builds on Point3R, COLMAP, and the Slot3R reconstruction evaluation protocol. See [third-party notices](THIRD_PARTY_NOTICES.md) for the vendored source revisions and licenses.
