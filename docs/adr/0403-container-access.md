# Share host resources and the project tree

The launcher gives the foreground container all GPUs, host IPC and host networking. It mounts the writable project at its host path and derives the default Hugging Face cache from that root. The reason for this choice was not recorded.

Governs [Runtime](../specification/runtime/README.md), [Serving](../specification/runtime/serving.md) and [`tools/serve_vllm_docker.sh`](../../tools/serve_vllm_docker.sh).
