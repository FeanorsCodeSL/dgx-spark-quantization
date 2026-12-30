# Pin the serving image for Nemotron

The launcher defaults to the Spark vLLM image tagged `20260428` because it loaded Nemotron's compressed-tensors build. The `20260415` image supported BF16 but failed a loader assertion on Nemotron's ungated squared-ReLU experts. The launcher retains the image override for other builds.

Governs [Runtime](../specification/runtime/README.md), [Serving](../specification/runtime/serving.md), [Model arguments](../specification/runtime/model-arguments.md) and [`tools/serve_vllm_docker.sh`](../../tools/serve_vllm_docker.sh).
