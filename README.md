# SGM3R

**Sparse Geometry-Guided Memory Correction for Streaming 3D Reconstruction**

SGM3R uses causal sparse SfM to correct where Point3R writes to its spatial memory. The current NeuralRGBD presets use `map8/query4` with a 6-pixel query PnP reprojection threshold. The method updates the map every eight model inputs and attempts localization every four model inputs after the first successful localization. Queries start with the eight most recent registered images and expand to all registered images on failure. A successful localization places the current point map and applies rigid B correction to the pointer positions written by that frame.

| NeuralRGBD frame cap, stride 2 | Query PnP threshold | Sequences | Acc ↓ (mm) | Comp ↓ (mm) | NC ↑ |
|---|---:|---:|---:|---:|---:|
| 300 | 6 px | 9 | 85.173 | 19.289 | 0.608310 |
| 400 | 6 px | 9 | 101.242 | 27.721 | 0.613700 |
| 300 | 12 px | 9 | 85.799 | 19.555 | 0.607314 |
| 400 | 12 px | 9 | 103.506 | 28.735 | 0.612265 |
| 500 | 12 px | 9 | 131.596 | 34.141 | 0.609227 |

The 6 px rows come from separate runs using the current NeuralRGBD baseline. The 12 px rows use causal prefixes of the archived 500-frame run. To reproduce the archived protocol, set `"pnp_max_error": 12.0` in the NeuralRGBD template. The 7Scenes template uses the map8/query4 schedule. The archived 7Scenes score of 76.243 mm Acc, 21.404 mm Comp, and 0.575169 NC belongs to the earlier map4/query4 run. [Method and configurations](docs/method.md)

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

The command builds the RGB feature cache, runs the causal SfM and Point3R pipeline, seals predictions, and scores with the Slot3R reconstruction evaluator. Read `metrics/n300/summary.json` and `metrics/n300/per_sequence.json`. The run directory also contains frame manifests, query and B event logs, and lossless point maps. For a small first run, set `"scenes": ["complete_kitchen"]` for NeuralRGBD or `"scenes": ["chess/seq-03"]` for 7Scenes.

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
