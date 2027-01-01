# User stories

Use this index to match each feature to the actions a person can take, their acceptance criteria and the checks that prove them. See [domain documents](../agents/domain.md) for identifiers.

| Story IDs | Capability | Feature and test contract |
|---|---|---|
| RUN-01 | [Run management](run-management/README.md) | [Start a model run](run-management/stories/run.md) |
| CARD-01 | [Run management](run-management/README.md) | [Prepare a release card](run-management/stories/card.md) |
| INSPECT-01 | [Quantization](quantization/README.md) | [Check the source structure](quantization/stories/inspection.md) |
| FP-01 | [Quantization](quantization/README.md) | [Build a text checkpoint](quantization/stories/fp8-dynamic.md) |
| GEMM-01 | [Quantization](quantization/README.md) | [Pack Qwen while keeping vision weights](quantization/stories/awq-gemm.md) |
| CT-01 | [Quantization](quantization/README.md) | [Check and convert Nemotron Omni](quantization/stories/awq-compressed-tensors.md) |
| HOLO-01 | [Quantization](quantization/README.md) | [Build a mixed-precision Holo4 pack](quantization/stories/holo4-basalt.md) |
| CAP-01 | [Runtime](runtime/README.md) | [Limit a conversion's memory](runtime/stories/memory-guard.md) |
| SERVE-01 | [Runtime](runtime/README.md) | [Serve a local build](runtime/stories/serving.md) |
| TEXT-01 | [Evaluation](evaluation/README.md) | [Check a model's replies](evaluation/stories/text.md) |
| MEDIA-01 | [Evaluation](evaluation/README.md) | [Check image, audio and video requests](evaluation/stories/media.md) |
| EVAL-01, EVAL-02 | [Evaluation](evaluation/README.md) | [Compare a build with its baseline](evaluation/stories/benchmark.md) |
| DRIFT-01 | [Evaluation](evaluation/README.md) | [Compare a build's predictions with the original](evaluation/stories/drift.md) |
