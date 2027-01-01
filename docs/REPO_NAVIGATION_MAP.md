# Repository navigation map

Task → the guide to read, the source to change and the tests that prove it.

| Task | Guide | Source | Tests |
|---|---|---|---|
| Change dependencies or conventions | [Engineering](specification/engineering/README.md) | [Requirements](../requirements.txt), [Git exclusions](../.gitignore) | `python -m pip check`, `git check-ignore -v` and [affected checks](agents/verify.md#gate-1-deterministic-checks-reference) |
| Change documentation enforcement | [Governance](DOCUMENTATION_GOVERNANCE.md) | [Configuration](knowledge-base.json), [checker](../scripts/docs/check_knowledge_base.py) | `python scripts/docs/check_knowledge_base.py` |
| Start a model run | [Start a run](specification/run-management/start-run.md) | [Template](../templates/run/README.md), [ignore rules](../.gitignore) | [Template copy and output boundaries](specification/run-management/stories/run.md#test-contract) |
| Review release metadata | [Model card](specification/run-management/model-card.md) | [Profiles](specification/run-management/card-profiles.md) | [Card preflight](specification/run-management/stories/card.md#test-contract) |
| Review the Holo4-27B pilots | [Evaluation](specification/evaluation/README.md) | [Pack identities](../runs/holo4-27b/README.md), [results, methods and limits](../runs/holo4-27b/REPORT.md) | [Pilot scope and scoring](specification/evaluation/stories/benchmark.md#test-contract) |
| Rebuild Holo4-27B or check its drift | [Conversion](specification/quantization/holo4-basalt.md) and [drift](specification/evaluation/drift.md) | [Holo4 recipes](../runs/holo4-27b/recipes) | [Layer choice and packing](specification/quantization/stories/holo4-basalt.md#test-contract) and [saved scores](specification/evaluation/stories/drift.md#test-contract) |
| Inspect sources and pack weights | [Quantization](specification/quantization/README.md) | [Qwen](../runs/qwen3.6-35b-distill/recipes), [Nemotron](../runs/nemotron-3-nano-omni-30b-a3b/recipes) and [Holo4](../runs/holo4-27b/recipes) | [Selection, recipe and checkpoint checks](specification/quantization/README.md#outcomes-to-preserve) |
| Change memory limits or start a service | [Runtime](specification/runtime/README.md) | [Guard](../tools/run_under_memcap.sh), [launcher](../tools/serve_vllm_docker.sh) | [Scope limits](specification/runtime/memory-guard.md#check-the-scope) and [usage errors and served identity](agents/verify.md#fast-per-ticket--per-bug-live-checks) |
| Check replies and task results | [Evaluation](specification/evaluation/README.md) | [Driver](../tools/run_eval_full.sh), [text](../runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py), [media](../runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py) | [Visible answers](agents/verify.md#fast-per-ticket--per-bug-live-checks), [media and full results](agents/verify.md#human-gated-full-sweeps) |
