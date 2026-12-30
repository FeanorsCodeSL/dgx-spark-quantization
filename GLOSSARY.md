# Glossary

Use these terms for model runs, conversion and evaluation in this repository. The [system specification](docs/specification/README.md) names the exact classes, commands and formats.

## Language

### Model runs

**Run**:
A collection of recipes, measurements and a report for one base model.
_Avoid_: job [one invocation of a command]

**Artifact**:
The output directory containing a converted model's weights and the files needed to load them.
_Avoid_: run [the work and evidence for the entire model]

**Model card**:
The description that travels with one artifact and identifies its source, use, credits and limitations.
_Avoid_: report [a comparison of the builds in one run]

### Quantization

**Routed expert**:
A feed-forward network the router can select for a token.
_Avoid_: shared expert [active for every token].

**Dense weight**:
A weight the recipe keeps outside its low-precision packing scheme.
_Avoid_: FP16 [the source may use another precision].

**Fused experts**:
Several experts stored together along one tensor dimension.
_Avoid_: shared expert [a routing role].

**AWQ**:
Activation-aware weight quantization. The Qwen GEMM build takes its storage layout from AutoAWQ and computes its codes by rounding weights directly.
_Avoid_: calibrated Qwen [the GEMM recipe reads no prompts].

**RTN**:
Round-to-nearest conversion from weight values alone.
_Avoid_: calibration [uses example inputs].

**Shard**:
One file holding part of a checkpoint's tensors.
_Avoid_: checkpoint [the full set of model files].

**FITQ**:
The converter and mixed-precision weight format for the [Muse text model](runs/muse-glimmer-1.5-30b/README.md). A size request such as `10G` targets GPU weights in decimal gigabytes.
_Avoid_: GPU memory limit [also accounts for runtime allocations].

**Healing**:
Tuning the scales in a separate copy of the converted model while preserving its packed codes.
_Avoid_: improvement [requires a held-out comparison].

### Runtime

**Memory guard**:
The wrapper that asks the operating system to limit a command and its child processes.
_Avoid_: GPU budget [a serving setting].

**Served name**:
The identifier the server advertises for a model and the client sends with each request.
_Avoid_: artifact path [the directory on disk], model ID [can refer to the source repository], revision [specific source snapshot].

**Drafter**:
An assistant model that proposes tokens for the main model to check during speculative decoding.
_Avoid_: speedup [depends on measured acceptance and processing cost].

### Evaluation

**Smoke check**:
A small request or set of requests that exposes serving failures before a full evaluation.
_Avoid_: benchmark [a scored task set], quality guarantee [a claim beyond the check].

**Baseline**:
The same model in its original BF16 weight format, measured under comparable settings.
_Avoid_: published score [a measurement under potentially different conditions].

**Percentage point**:
One unit of difference between two scores expressed as percentages.
_Avoid_: percent change [relative to a starting value].

**Retention**:
The smaller build’s score as a percentage of the original score on the same questions. Undefined for a zero baseline.
_Avoid_: accuracy [the score itself], agreement [how often both answers match].

### Verification

**Classifier check**:
A local test of which Nemotron weights the selection helper marks for packing.
_Avoid_: conversion test [a check of the weight writer], loader test [a check that the runtime can read the build]
