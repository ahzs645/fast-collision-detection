# FastCollision (`st-knn` vs. `bvh8` on Apple Metal)

## WebGPU experiment in this fork

This fork adds an experimental browser ST-kNN adaptation, WebGPU contact viewer, and independent CPU/GPU validation suite in [`webgpu/`](webgpu/README.md). See that directory for the API, local demo instructions, limitations, and measured validation reports. It is separate from the native benchmark and is not a full physics solver.

**[Try the live WebGPU demo](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/)** · **[Measured browser results](webgpu/results/README.md)**

![ST-kNN Pipeline](docs/st_knn_fig1.svg)

A standalone, zero-dependency GPU self-collision detection module & **crowdsourced open benchmark** for deformable meshes and cloth on Apple Silicon (Metal 3/4):

- **`st-knn`** (*Spatio-Temporal k-NN*): Graph-JFA Top-K temporal propagation + alternating lossy rotating spatial hash sampler. Read the 1-page mini-paper: **[docs/st_knn_paper.html](docs/st_knn_paper.html)**.
- **`bvh8`** (*Newton-Style 8-Wide BVH8*): 96-byte conservative FP16 8-wide GPU BVH8 with component-aware spatial-median splits and 3-dispatch fused refit + query.
- **`meshlet-knn`** (*2-Level FP16 Meshlet + Temporal Reuse*, Metal + CUDA, PR #58+): ≤32F/≤32V meshlets under a flat 2-level FP16 `SuperBox32`/`MeshletBox32` broadphase with CFL-gated `s=6` temporal reuse and VT-derived + Graph-JFA EE.

> **Crowdsourced Paper Experiment:** Want to become a co-author? Ship a PR that improves speed or quality of either `st-knn` or `bvh8`, adds a stronger baseline, or fixes a bug. See **[CONTRIBUTING.md](CONTRIBUTING.md)** and **[AUTHORS.md](AUTHORS.md)** — no need to DM, just paste your `bash scripts/score.sh` output in a PR!

---

## 1-Command Scoreboard (~10 seconds, Zero Dependencies)

```bash
git clone https://github.com/LuckyIYI/fast-collision-detection
cd fast-collision-detection
bash scripts/score.sh
```

Grades both `st-knn` and `bvh8` against a **frozen, independent exact CPU spatial-hash oracle** (`Sources/fcd-bench/Oracle.swift` / `cuda/bench/oracle.hpp`) across **12 dynamic over-time trajectories (Suite v3)** — 9 regular-grid stress scenes (`8K Two-Layer Shear`, `8K Folding Impact`, `8K Single-Layer Fold`, `8K Rotated Crossing`, `32K Two-Layer Shear`, `32K Single-Layer Fold`, `8K Tight Twist`, `8K Fast Flick`, `Coarse X-Crossing`) plus **3 unstructured, irregular-valence, ID-shuffled scenes** (`10K Unstructured Fold`, `12K Irregular Sleeve` 3D shell, `Coarse-on-Fine Contact`) — reporting median-of-3 hardware GPU `ms/step`, 3-substep temporal recall on critical near-penetration contacts (`d < 0.5r`) and Top-4 contacts (`VT` + `EE`), bloat ratio, and illegal-pair count.

### Current Scoreboard — Suite v3 (12 scenes — see [LEADERBOARD.md](LEADERBOARD.md))

**Active Hillclimb Targets** (`st-knn` & `bvh8`) vs. **Reference Baselines** (`grid-hash`, `Metal Hardware RT`, `BVTT Front Tracking`, `Newton/Warp`, `GIPC Morton LBVH`):

#### Apple M5 (Metal, `bash scripts/score.sh` — Suite v3, 12 scenes)
| Category | Backend | Sum GPU ms (12 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Hillclimb | `bvh8 (exact, s=1)` | **5.717 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| Hillclimb | `bvh8 (amort, s=2)` | **4.777 ms** | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| Hillclimb | `st-knn (hash s=2)` | **4.118 ms** | 99.9% | 99.6% | 99.7% | 98.4% | 0.31x | PASS |
| Hillclimb | `st-knn (hash s=1)` | **4.745 ms** | 100.0% | 99.6% | 99.9% | 98.6% | 0.31x | PASS |
| Challenger | `meshlet-knn (s=6)` (PR #58+) | **2.590 ms** | 99.9% | 98.9% | 99.4% | 97.4% | 0.31x | PASS |
| Reference | `grid-hash (exact)` | **31.054 ms** | 99.7% | 99.2% | 99.8% | 99.3% | 0.31x | PASS |

*(External Suite v2 9-scene Metal references on Apple M5: `Metal Hardware RT` [`baselines/metal_rt/`] **42.280 ms**, `BVTT Front Tracking` [`baselines/bvtt_front/`, Tang et al. style] **64.675 ms**, vs. `st-knn (hash s=2)` **2.465 ms** on the same 9 scenes.)*

#### NVIDIA Tesla T4 (CUDA, `bash scripts/score_cuda.sh --device-only` — Suite v3, 12 scenes)
| Category | Backend | Sum GPU ms (12 scenes) | Avg VT Crit (`<0.5r`) | Avg EE Crit (`<0.5r`) | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Hillclimb | `bvh8 (exact, s=1)` | **6.428 ms** | 100.0% | 100.0% | 100.0% | 100.0% | 0.31x | PASS |
| Hillclimb | `bvh8 (amort, s=2)` | **5.380 ms** | 100.0% | 98.2% | 98.8% | 97.7% | 0.52x | PASS |
| Hillclimb | `st-knn (hash s=2)` | **4.234 ms** | 99.9% | 99.6% | 99.7% | 98.5% | 0.31x | PASS |
| Hillclimb | `st-knn (hash s=1)` | **5.422 ms** | 100.0% | 99.6% | 99.9% | 98.6% | 0.31x | PASS |
| Challenger | `meshlet-knn (s=6)` (Metal + CUDA) | **2.112 ms** | 99.9% | 99.0% | 99.4% | 97.4% | 0.31x | PASS |
| Reference | `grid-hash (exact)` | **25.337 ms** | 99.7% | 99.1% | 99.8% | 99.3% | 0.31x | PASS |
| Reference | `Newton / Warp` (default `16/32` slots, PR #68) | **33.781 ms*** | 68.8% | 87.9% | 72.0% | 90.5% | 3923x | FAIL |
| Reference | `Newton / Warp` (overflow-free `201/351` slots) | **34.832 ms*** | 100.0% | 100.0% | 100.0% | 99.8% | 3923x | REF |
| Reference | `GIPC Morton LBVH` (`baselines/gipc_lbvh/`, 9 scenes, T4) | **299.354 ms** | exhaustive | exhaustive | — | — | — | REF |

*\*Newton / Warp scored on Suite v3 (PR #68, 18× slower than `st-knn s=2` on the same GPU); default `16/32` slots silently drop 95M VT / 435M EE entries (`12.4%` VT Crit on 32K Fold). Pure stock Warp `st-knn` (`python/fast_collision_warp.py`, PR #56) runs **1.50× faster** than native CUDA `st-knn` on NVIDIA L40 (`0.651 ms` vs `0.979 ms`, `99.92% VT / 99.15% EE` crit).*

> **Hillclimb vs. Reference Baselines:** Contributors should focus PRs on the active hillclimb targets (**`st-knn`**, **`bvh8`**, and **`meshlet-knn`** on Metal & CUDA). Reference baselines (`grid-hash`, `Newton/Warp`, and external academic runners under `baselines/` / `python/bench_*`) are kept as close to upstream "as-is" as possible for fair paper comparisons and are **not** hillclimb targets.

*Open challenges right now (Suite v3 — 12 scenes):*
- **ST-kNN hackers:** `st-knn (s=2)` hits **99.9% VT / 99.6% EE** (`s=1`: **100.0% VT / 99.6% EE**) across all 12 scenes at **`4.12 ms`** on M5 / **`4.23 ms`** on T4 — push native Metal/CUDA `st-knn` under **`2.5 ms`** (e.g., cooperative 4-thread-per-query SIMD/warp execution as in PR #56!) without losing recall!
- **Meshlet-kNN hackers:** `meshlet-knn (s=6)` now runs on both **Metal (`2.59 ms`, M5)** and **CUDA (`2.11 ms`, T4 — 2.0× faster than `st-knn s=2`!)** at **`99.9%` VT / `99.0%` EE** crit — push EE recall past `99.5%` and/or cut discovery cost under `1.8 ms`!
- **BVH8 hackers:** `bvh8 (exact, s=1)` is down to **`5.72 ms`** on M5 / **`6.43 ms`** on T4 — push it under **`5.0 ms`** on M5 across all 12 scenes while preserving `100.0%` recall!

---

## Zero-Overhead Metal Solver Integration (SwiftPM)

Add `FastCollision` to your `Package.swift` and encode directly into your solver's existing `MTLComputeCommandEncoder` (zero extra command buffers, zero copies):

```swift
import FastCollision

let mesh = CollisionMesh(restPositions: restPos, faces: faces)
let collision = try FastCollisionEngine(
    device: device,
    queue: queue,
    mesh: mesh,
    config: CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 2)
)

// Inside your substep MTLComputeCommandEncoder:
collision.encodeDetect(
    encoder: enc,
    positions: bufPos,
    queryRadius: queryRadius,
    vtPairV: bufVtPairV,
    vtPairF: bufVtPairF,
    eePair0: bufEePair0,
    eePair1: bufEePair1,
    counters: bufCounters // atomic_uint[0] = vtCount, atomic_uint[1] = eeCount
)
```

## C99 Interface (`include/fast_collision.h`)

Build `libFastCollisionC.dylib` via `bash scripts/build.sh`:

```c
#include "fast_collision.h"

FcdConfig cfg;
fcd_default_config(FCD_BACKEND_ST_KNN, 0.0075f, &cfg);
FcdDetector* det = fcd_create(rest_pos, vertex_count, faces, face_count, &cfg);
FcdDetectStats stats;
fcd_detect(det, cur_pos, 0.0075f, vt_v, vt_f, ee_0, ee_1, &stats);
fcd_destroy(det);
```

## Python Interface (`python/fast_collision.py`)

```bash
# Apple Metal (macOS)
bash scripts/build.sh
# NVIDIA CUDA (Linux)
bash scripts/build_cuda.sh
# NVIDIA CUDA (Windows PowerShell)
powershell -ExecutionPolicy Bypass -File scripts/build_cuda.ps1

python3 python/bench_temporal.py
```

```python
from fast_collision import CollisionDetector

det = CollisionDetector(rest_positions, faces, backend="st-knn", query_radius=0.0075)
vt_pairs, ee_pairs, gpu_ms = det.detect(positions)
```

## Pure Warp backend

`python/fast_collision_warp.py` implements spatio-temporal top-four collision detection with Warp kernels. It supports device arrays, CUDA Graph replay, and compact device output without a custom C++ extension. Python 3.11+ and Warp 1.20+ are required.

```bash
uv sync --locked
PYTHONPATH=python uv run python your_solver.py
# Compare against the unchanged CUDA implementations and Suite v3 oracle:
bash scripts/score_warp.sh --json .build/cuda/warp_results.json
```

```python
from fast_collision_warp import WarpCollisionDetector

det = WarpCollisionDetector(rest_positions, faces, query_radius=0.0075)
vt_pairs, ee_pairs = det.detect(positions)  # NumPy input/output
# Or enqueue directly with a contiguous wp.array[wp.vec3]:
det.encode(positions_gpu)
```

See [usage, implementation, and measured results](docs/warp.md) for graph integration, approximation limits, and benchmark methodology. Reserve the GPU when benchmarking on a shared machine.

On an NVIDIA L40 with CUDA 13.4, the pure Warp implementation totals **0.651 ms** across Suite v3 versus **0.979 ms** for current CUDA ST-kNN (**1.50× faster**) and **1.631 ms** for CUDA BVH8 (**2.50× faster**). Average VT recall is higher than ST-kNN's, while EE recall is about 0.42 percentage points lower; recall is also lower than BVH8's. All 12 scenes are faster in this run. The full report includes every scene, source hashes, and the historical comparisons.

## NVIDIA CUDA Backend (`cuda/`)

Full feature-parity CUDA C++17 port of both **`st-knn`** and **`bvh8`** (96-byte conservative FP16 `__half2` nodes, warp-level prefix-sum compaction, identical C99 ABI `include/fast_collision.h`, plus zero-copy CUDA stream / CUDA Graph integration via `cuda/include/fast_collision_cuda.h`).

```bash
# Linux (auto-detects local GPU arch, or set FCD_CUDA_ARCH=sm_89)
bash scripts/score_cuda.sh                 # standalone sync C ABI (mirrors fcd-bench)
bash scripts/score_cuda.sh --device-only   # zero-copy device stream (mirrors encodeDetect)

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/score_cuda.ps1 --device-only
```

Zero-copy solver integration directly into an existing `cudaStream_t` (CUDA Graph capturable, zero host copies/sync):

```c
#include "fast_collision_cuda.h"

int32_t ran = fcd_cuda_encode_detect(
    det, d_positions, 0.0075f,
    d_vt_v, d_vt_f, d_ee_0, d_ee_1, d_counters,
    0, 0, stream
);
```

## License

MIT — see [LICENSE](LICENSE).
