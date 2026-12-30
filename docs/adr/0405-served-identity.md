# Check service identity before evaluation

A service can respond while exposing the wrong model. The operator checks the advertised name and visible answers before benchmarking because measuring a different build would mislabel its scores. The [evaluation driver](../../tools/run_eval_full.sh) rejects a mismatched first model ID before starting tasks.

Governs [Runtime](../specification/runtime/README.md), [Serving](../specification/runtime/serving.md), [Model arguments](../specification/runtime/model-arguments.md) and [`tools/serve_vllm_docker.sh`](../../tools/serve_vllm_docker.sh).
