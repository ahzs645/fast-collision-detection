# Browser experiment results

## Current: dynamic workloads and GPU contact response

[Read the phase-two measurements](PHASE2.md) for the paired baseline/quality backend comparison, all twelve upstream trajectories, independent sampled-query scoring, optional GPU timestamps, and the GPU-resident cloth response example.

The measured implementation is commit [`27bb7fa`](https://github.com/ahzs645/fast-collision-detection/commit/27bb7faf03f611cf58beb06149c2f0906a02e5ae). These larger tests ran on **Chromium / SwiftShader**, a software adapter. The earlier Apple Metal test below applies to the initial implementation only.

- [Interactive cloth response example](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/simulation/)
- [Paired trajectory benchmark](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/benchmark/)
- [Backend API and accuracy limits](../BACKENDS.md)
- [Workload generator parity check](2026-12-09-upstream-generator-parity.json)

## Initial prototype: hardware feasibility

[Read the original report](PHASE1.md) for the initial 13-case validation on Chrome / Apple Metal and Chromium / SwiftShader, small-fixture recall, the first viewer screenshot, and timing qualifications.

- [Initial Apple Metal JSON](2026-12-09-chrome-metal.json)
- [Initial SwiftShader JSON](2026-12-09-chromium-swiftshader.json)

Both stages are experimental discrete proximity detection. The reports distinguish nearest-four recall from all contacts within a radius, sampled accuracy from whole-mesh accuracy, and software execution from physical-GPU performance.
