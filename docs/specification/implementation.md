# Implementation map

Use this map to find the owner of a file or directory. Directory rows cover that directory alone. Only an explicit `/**` also covers descendants. The evaluation probes share a recipe folder with the quantizer. `KB-MAP` fails when a path that a `source_areas` glob in `docs/knowledge-base.json` matches has no row here.

| Source path | Capability |
|---|---|
| `.gitignore` | [Engineering](engineering/README.md) |
| `artifacts/README.md` | [Run management](run-management/README.md) |
| `docs/agents/**` | [Engineering](engineering/README.md) |
| `docs/knowledge-base.json` | [Engineering](engineering/README.md) |
| `requirements.txt` | [Engineering](engineering/README.md) |
| `runs` | [Run management](run-management/README.md) |
| `runs/muse-glimmer-1.5-30b` | [Run management](run-management/README.md) |
| `runs/muse-glimmer-1.5-30b/README.md` | [Run management](run-management/README.md) |
| `runs/muse-glimmer-1.5-30b/REPORT.md` | [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes` | [Quantization](quantization/README.md), [Runtime](runtime/README.md), [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_build.py` | [Quantization](quantization/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_parity.py` | [Quantization](quantization/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_source.json` | [Quantization](quantization/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/test_muse_build.py` | [Quantization](quantization/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/test_muse_parity.py` | [Quantization](quantization/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_serve.py` | [Runtime](runtime/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/test_muse_serve.py` | [Runtime](runtime/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_score_runtime.py` | [Runtime](runtime/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/test_muse_score_runtime.py` | [Runtime](runtime/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_probe.py` | [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/test_muse_probe.py` | [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_eval.py` | [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/test_muse_eval.py` | [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/muse_likelihood.py` | [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/recipes/test_muse_likelihood.py` | [Evaluation](evaluation/README.md) |
| `runs/muse-glimmer-1.5-30b/results/**` | [Evaluation](evaluation/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b` | [Run management](run-management/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/README.md` | [Run management](run-management/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/REPORT.md` | [Evaluation](evaluation/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes` | [Quantization](quantization/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes/.gitkeep` | [Quantization](quantization/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes/_classify.py` | [Quantization](quantization/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes/_smoke_probes.py` | [Evaluation](evaluation/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes/awq_compressed_tensors.py` | [Quantization](quantization/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes/inspect_modules.py` | [Quantization](quantization/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py` | [Evaluation](evaluation/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/recipes/test_module_classify.py` | [Quantization](quantization/README.md) |
| `runs/nemotron-3-nano-omni-30b-a3b/results/**` | [Evaluation](evaluation/README.md) |
| `runs/qwen3.6-35b-distill` | [Run management](run-management/README.md) |
| `runs/qwen3.6-35b-distill/README.md` | [Run management](run-management/README.md) |
| `runs/qwen3.6-35b-distill/REPORT.md` | [Evaluation](evaluation/README.md) |
| `runs/qwen3.6-35b-distill/recipes` | [Quantization](quantization/README.md) |
| `runs/qwen3.6-35b-distill/recipes/awq_gemm.py` | [Quantization](quantization/README.md) |
| `runs/qwen3.6-35b-distill/recipes/fp8_dynamic.py` | [Quantization](quantization/README.md) |
| `runs/qwen3.6-35b-distill/recipes/inspect_modules.py` | [Quantization](quantization/README.md) |
| `runs/qwen3.6-35b-distill/results/**` | [Evaluation](evaluation/README.md) |
| `scripts/docs` | [Engineering](engineering/README.md) |
| `scripts/docs/check_knowledge_base.py` | [Engineering](engineering/README.md) |
| `templates` | [Run management](run-management/README.md) |
| `templates/run` | [Run management](run-management/README.md) |
| `templates/run/README.md` | [Run management](run-management/README.md) |
| `templates/run/REPORT.md` | [Run management](run-management/README.md) |
| `templates/run/recipes` | [Run management](run-management/README.md) |
| `templates/run/recipes/.gitkeep` | [Run management](run-management/README.md) |
| `templates/run/results` | [Run management](run-management/README.md) |
| `templates/run/results/.gitkeep` | [Run management](run-management/README.md) |
| `tools` | [Runtime](runtime/README.md) |
| `tools/run_eval_full.sh` | [Evaluation](evaluation/README.md) |
| `tools/run_under_memcap.sh` | [Runtime](runtime/README.md) |
| `tools/serve_vllm_docker.sh` | [Runtime](runtime/README.md) |
