# Observed browser validation — 9 December 2026

This experiment compiled and executed WGSL compute shaders in Chrome on an Apple Metal adapter and in headless Chromium with SwiftShader. Both runs passed all 13 prototype GPU validation cases. The independent CPU suite passed 13 of 13 tests.

These are small-fixture feasibility results. They do not establish upstream benchmark parity, production accuracy, or collision-free simulation.

![WebGPU viewer running on the tested Apple Metal adapter](demo-chrome.jpg)

## Reproduce and inspect

- [Live interactive demo](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/) — click **Run validation** to measure your own device.
- [Dedicated validation page](https://projects.ahmadjalil.com/fast-collision-detection/webgpu/test/).
- [Tested implementation commit](https://github.com/ahzs645/fast-collision-detection/commit/b08ceb7928b80075399080424f1fb02df5274e50).
- [Initial CI run](https://github.com/ahzs645/fast-collision-detection/actions/runs/48267904786).
- Raw reports: [Chrome / Apple Metal](2026-12-09-chrome-metal.json), [Chromium / SwiftShader](2026-12-09-chromium-swiftshader.json).

The hardware report was copied from the visible JSON after pressing the demo's validation button. The live device badge reported `apple · metal-3`; Chrome reported version 158. That first demo build omitted adapter fields from its report, so the unmodified raw JSON has `adapter: {}`. A subsequent UI-only fix passes those fields into future reports. No specific Apple chip model was exposed or inferred from the browser's reduced user-agent string.

The CI report comes from the workflow artifact for the same implementation commit. It reports `vendor: google`, `architecture: swiftshader`, and `isFallbackAdapter: true`. That is software-backend coverage, not a hardware speed measurement.

## Contact recall on the Apple Metal run

Each number below is the minimum across steps 0, 1, 2, and 3. VT means vertex–triangle, EE means edge–edge. Scoring compares the approximate nearest four eligible contacts with exhaustive CPU geometry, allowing equivalent distance ties at the fourth-contact boundary.

| Fixture | Vertices | Triangles | Minimum VT Top-4 recall | Minimum EE Top-4 recall |
|---|---:|---:|---:|---:|
| Sliding layers | 128 | 196 | 100.00% | 100.00% |
| Folding sheet | 144 | 242 | 97.32% | 100.00% |
| Crossing edges | 8 | 4 | 100.00% | 100.00% |
| Degenerate geometry | 9 | 3 | 100.00% | 100.00% |
| Irregular mesh | 128 | 196 | 100.00% | 99.65% |
| Translated layers | 128 | 196 | 98.87% | 98.91% |
| Empty mesh | 0 | 0 | Vacuous pass | Vacuous pass |

The fixed acceptance policy required at least 90% Top-4 recall for each frame of the mesh fixtures, 100% for the crossing/degenerate fixtures, valid eligibility, no duplicate pairs, and no unexpected output-capacity overflow. Empty geometry is an API/dispatch regression test and provides no contact-accuracy evidence.

Passing does not mean every expected contact was found. The first folding-sheet frame missed 14 of the 522 CPU Top-4 reference contacts under the tie-aware score. Its later three frames scored 100% VT Top-4 recall. The raw report also exposes critical-contact and all-within-radius recall. Neither is interchangeable with Top-4 recall; critical recall is reported but is not an additional acceptance gate.

Lossy hash reservoirs saturated on several mesh fixtures. Those counters are recorded separately from output overflow and are not direct counts of missed contacts. Reservoir scheduling can vary between runs and adapters, so these observations are not recall guarantees.

## API and integration checks

All six additional cases passed on both backends:

- External GPU position-buffer input.
- Deliberately tiny output capacity, with dropped pairs reported.
- Radius changes and reset.
- Two encodes in one submission preserving different radii.
- Full adjacency eligibility at a vertex with eleven neighbors.
- Invalid face indices and incorrect position-array length rejected.

No illegal pairs, duplicate pairs, unexpected output-capacity overflow, or uncaptured GPU errors were observed in the regular scene cases. The explicit overflow case intentionally dropped contacts and verified their counters.

The connected-browser UI checks covered changing from sliding layers to a fold and crossing edges, pause/play, reset, and contact highlight toggling. The viewer rendered mesh geometry and highlighted contacts, and no warning/error console entries were observed.

## Timing and remaining scope

On the Apple run, the four sliding-layer detections took approximately 2.5–3.6 ms each including submission, GPU completion, and CPU readback. The whole validation suite took 424 ms, including CPU reference work and setup. These are incidental wall-clock observations on tiny scenes, not a benchmark distribution or GPU-only timings.

Only Chrome on this Apple adapter and Chromium/SwiftShader were executed. Safari, Firefox, mobile devices, other physical GPU vendors, large meshes, long trajectories, and device-loss recovery remain unverified. The upstream native Suite v3 uses different scenes and an evaluation protocol that is not directly comparable.

The animation is prescribed. This backend detects discrete proximity contacts; it does not apply collision response, perform continuous collision detection, or guarantee prevention of interpenetration. The next useful experiment is the upstream dynamic workload at realistic mesh sizes with GPU-resident positions and downstream contact consumption.
