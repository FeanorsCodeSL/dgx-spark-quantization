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

**GPTQ**:
Calibrated rounding that adjusts the remaining weights to offset the error of those already rounded.
_Avoid_: RTN [reads no examples].

**NVFP4**:
NVIDIA's 4-bit floating-point weight format with one 8-bit scale per 16 values.
_Avoid_: FP4 [names no scale layout].

**Drafter**:
A small model that proposes tokens for the main model to accept or reject.
_Avoid_: assistant [the role that replies in a conversation].

**Shard**:
One file holding part of a checkpoint's tensors.
_Avoid_: checkpoint [the full set of model files].

### Runtime

**Memory guard**:
The wrapper that asks the operating system to limit a command and its child processes.
_Avoid_: GPU budget [a serving setting].

**Served name**:
The identifier the server advertises for a model and the client sends with each request.
_Avoid_: artifact path [the directory on disk], model ID [can refer to the source repository], revision [specific source snapshot].

### Evaluation

**Smoke check**:
A small request or set of requests that exposes serving failures before a full evaluation.
_Avoid_: benchmark [a scored task set], quality guarantee [a claim beyond the check].

**Baseline**:
The same model in its original BF16 weight format, measured under comparable settings.
_Avoid_: published score [a measurement under potentially different conditions].

**Drift**:
How far a build's next-token predictions move from the baseline on the same text.
_Avoid_: accuracy loss [a change in task scores].

**Percentage point**:
One unit of difference between two scores expressed as percentages.
_Avoid_: percent change [relative to a starting value].

### Verification

**Classifier check**:
A local test of which Nemotron weights the selection helper marks for packing.
_Avoid_: conversion test [a check of the weight writer], loader test [a check that the runtime can read the build]
