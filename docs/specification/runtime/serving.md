# Start and stop a local vLLM service
[Runtime](README.md) · [System specification](../README.md)

Use the [Docker launcher](../../../tools/serve_vllm_docker.sh) to validate one artifact or source snapshot on an authorized Linux GPU host. The server belongs to vLLM. The script supplies the container settings and forwards arguments.

## Flow

1. Complete [service preparation](../../agents/verify.md#prerequisites-and-environment-setupteardown). Verify the GPU, port, model, image and output directory before starting. Use an absolute model path inside the mount, including any symlink targets. A Hugging Face ID can trigger network access. The wrapper has no offline switch.
2. In a separate terminal at the repository root, run `bash tools/serve_vllm_docker.sh "$model" --host 127.0.0.1 --port 18080` with the [arguments for that build](model-arguments.md). The first argument becomes `MODEL`. Docker executes `vllm serve "$MODEL" --trust-remote-code "$@"` with every remaining argument in order. Those arguments go to vLLM, so they cannot add Docker mounts or detach the container.
3. Track the foreground process and container ID. Follow the [playbook's readiness deadline](../../agents/verify.md#prerequisites-and-environment-setupteardown). In the probe terminal, [check the exact ID and four visible replies](../../agents/verify.md#fast-per-ticket--per-bug-live-checks) using the chosen served name in both checks. A listening port or a matching alias alone cannot establish which weights loaded. Confirm the model path in the startup log.
4. Stop on a Docker error, loader failure, timeout, unexpected ID or wrong answer. Retain the relevant redacted logs before exit. Only proceed to [evaluation](../evaluation/README.md) after validation.
5. On success, failure or cancellation, press Ctrl+C in the owned foreground terminal. Docker receives `--rm` for automatic container removal on exit. Verify the owned ID disappears and the listener closes before another run. Follow [cleanup rules](../../agents/verify.md#prerequisites-and-environment-setupteardown) for outputs. The bind mount persists.

## Limits

- Docker receives `--gpus all --ipc=host --network host`. The wrapper sets neither a listening address nor authentication. Pass an explicit loopback address. Review the image, repository contents and model code before allowing execution with this access.
- `PROJECT_ROOT` defaults to the parent of the script directory. Docker mounts that entire host directory read-write at the same path and makes it the working directory. `HF_HOME` defaults to `$PROJECT_ROOT/hf-cache`. The container receives `HF_HOME` and `TRANSFORMERS_CACHE` at that path and `HF_HUB_CACHE` at `$HF_HOME/hub`. A cache override outside the project adds no mount. For snapshots downloaded directly under `hf-cache/models--…`, pass the snapshot path explicitly.
- `VLLM_IMAGE` defaults to `ghcr.io/spark-arena/dgx-vllm-eugr-nightly-tf5:20260428`. As with both path variables, an empty value selects the default. The script can pull a missing image. It checks argument count only and delegates loading, option checks and startup to Docker and vLLM.

## Decisions

See [image choice](../../adr/0402-serving-image.md), [host access](../../adr/0403-container-access.md), [model code](../../adr/0404-model-code.md) and [service identity](../../adr/0405-served-identity.md).
