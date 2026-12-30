# Allow model code at startup

The launcher always passes `--trust-remote-code` because the Nemotron wrapper imports custom modules including `modeling_nemotron_h.py` and its audio and vision dependencies. The same permission applies even when the caller supplies a local model, so the operator must review the code before launch.

Governs [Runtime](../specification/runtime/README.md), [Serving](../specification/runtime/serving.md) and [`tools/serve_vllm_docker.sh`](../../tools/serve_vllm_docker.sh).
