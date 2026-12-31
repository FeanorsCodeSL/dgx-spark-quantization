# Holo4-27B model files

Use this index to identify the three Holo4-27B packs in the [pilot methods](REPORT.md). Each pack is a model file for Basalt. Stock NVFP4 is the reference for separate comparisons with K22 and K28.

| Pack | Reference filename | Served model ID | File SHA-256 |
|---|---|---|---|
| Stock NVFP4 | `Holo4-27B-NVFP4.basalt` | `holo4-stock` | `1dfa3117491fb7489accaa78646273412ea5e50ba6318cfdabcc25438aeeecd9` |
| K22 | `Holo4-27B-K22-FP8-GPTQ-NVFP4.basalt` | `holo4-k22` | `f5ebbfc8066b9c1c62cc7b36c1cc852f03c80265f8a287bccb8140665f4c3f07` |
| K28 | `Holo4-27B-K28-FP8-GPTQ-NVFP4.basalt` | `holo4-k28` | `4872019e040d76de9212da9b2ad610d041102cd5049b9b94b24ab521f61a25a1` |

The SHA-256 digest identifies the exact file contents even if the filename changes. Use Basalt 0.12.0 on one NVIDIA GeForce RTX 5090. The executable SHA-256 is `71fd53d5ac831b597d670aa6fe91fd0760f8335c639d7f27a5afc88a16fcd844`. Check the file hashes and runtime version before serving. Each fresh server must advertise only its assigned ID and return it with each response.

This run documents how to compare existing packs. It contains no conversion recipe or weights.

[All models](../../README.md#choose-a-model) · [Evaluation](../../docs/specification/evaluation/README.md)
