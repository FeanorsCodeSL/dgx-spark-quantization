# Decision records

Look here for active choices grouped by capability. Follow [documentation governance](../DOCUMENTATION_GOVERNANCE.md#principles) when recording or replacing one.

## Engineering

- [0100 — Keep model-specific logic in its run](0100-model-specific-logic.md)
- [0101 — Pin the evaluation harness](0101-evaluation-dependency.md)
- [0102 — Check documentation directly in Gate 1](0102-documentation-check.md)
- [0103 — Pin shared rules in one place](0103-shared-rules.md)

## Run management

- [0200 — Group sibling builds by base model](0200-run-per-base.md)
- [0201 — Copy one portable run template](0201-run-template.md)
- [0202 — Keep local weights under artifacts](0202-local-weights.md)
- [0203 — Package one model per artifact](0203-model-package.md)
- [0204 — Review release metadata before manual publication](0204-manual-release.md)

## Quantization

- [0300 — Inspect the loaded model on CPU](0300-inspection.md)
- [0301 — Match Qwen expert storage to each loader](0301-qwen-experts.md)
- [0302 — Use dynamic FP8 for Qwen text](0302-fp8-precision.md)
- [0303 — Convert Qwen FP8 in place](0303-fp8-memory.md)
- [0304 — Pack Qwen weights with data-free rounding](0304-gemm-format.md)
- [0305 — Concentrate INT4 on routed experts](0305-int4-selection.md)
- [0306 — Use symmetric packed groups of 64 for Nemotron](0306-nemotron-format.md)
- [0307 — Calibrate the inner Nemotron language model](0307-nemotron-calibration.md)
- [0308 — Cover source and runtime names in dense exceptions](0308-nemotron-names.md)
- [0309 — Stream checkpoint tensors into shards](0309-bounded-output.md)
- [0310 — Stage FP8 and Nemotron beside their destinations](0310-staging.md)
- [0311 — Write Qwen GEMM shards directly into the destination](0311-gemm-output.md)
- [0312 — Require Muse logit parity and independent weight selection](0312-fitq-muse.md)

## Runtime

- [0400 — Limit memory inside a systemd scope](0400-process-limits.md)
- [0401 — Choose the scope manager before launch](0401-scope-manager.md)
- [0402 — Pin the serving image for Nemotron](0402-serving-image.md)
- [0403 — Share host resources and the project tree](0403-container-access.md)
- [0404 — Allow model code at startup](0404-model-code.md)
- [0405 — Check service identity before evaluation](0405-served-identity.md)
- [0406 — Measure Muse with one Lightning renderer](0406-fitq-muse.md)
- [0407 — Export the complete Muse next-token distribution](0407-muse-scoring.md)

## Evaluation

- [0500 — Check the first advertised model before scoring](0500-served-name.md)
- [0501 — Use chat for GSM8K and raw completions for multiple choice](0501-scoring-endpoints.md)
- [0502 — Compare each build with its own BF16 baseline under matched conditions](0502-baseline.md)
- [0503 — Retain summaries and logs alongside the reported scores](0503-retention.md)
- [0504 — Separate media request checks from answer quality](0504-media-verdicts.md)
- [0505 — Measure NVIDIA's NVFP4 checkpoint directly](0505-nvfp4.md)
- [0506 — Compare generated Muse answers on a frozen pilot](0506-fitq-muse.md)
- [0507 — Score every Muse choice with the benchmark harness](0507-muse-likelihood.md)
