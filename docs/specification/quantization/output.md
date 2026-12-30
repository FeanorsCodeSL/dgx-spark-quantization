# Verify a checkpoint or recover from a failed save
[Quantization](README.md) · [System specification](../README.md)

Use these checks before conversion, before serving and after interruption.

## Preparation

1. Get approval for the full job. Use Bash at the repository root with [dependencies](../engineering/README.md) and the [guard](../runtime/README.md). Verify trusted source, cache and disk capacity. Reserve a fresh, exclusive output path and its temporary siblings under [artifacts](../run-management/README.md).
2. For either AWQ script verify nonempty local `SRC_DIR` and `DST_DIR` inputs before conversion. Missing or empty values become the working directory. Check `config.json`, `model.safetensors.index.json` and all referenced shards in the source snapshot. Keep input separate from output.
3. Stop if any destination or staging path is occupied. Every writer rejects a nonempty destination on its initial check. FP8 performs that check only at save time. Both sibling writers recursively remove a colliding `.tmp.<pid>` directory. FP8 also removes a destination that appears or fills during saving.

## Flow

1. Require exit zero and the final completion message. FP8 stages in `<SAVE_DIR>.tmp.<pid>` with a 5 GiB target per shard. Nemotron stages in `<DST_DIR>.tmp.<pid>` with a 4 GiB target and rechecks the destination before renaming. Qwen GEMM writes temporary shards directly under `DST_DIR` with a 4 GiB target. No writer splits a single tensor to meet the target.
2. Compare the index's `weight_map` against the keys in each named `model-NNNNN-of-MMMMM.safetensors` file. Reject missing, duplicate, extra or temporary shards. Compare the recipe's expected keys and configuration, check tokenizer files and verify any custom Python against source. FP8 totals tensor bytes in the index. Both AWQ writers total file sizes.
3. On failure preserve logs and isolate partial output. FP8 tries to append `.FAILED` to staging on save exceptions. A kill may leave ordinary temporary names. Qwen GEMM can leave final shard names and an index without configuration. Inspect the error, resolve the cause and restart with a fresh destination. Never combine attempts.
4. Use [runtime](../runtime/README.md) and [evaluation](../evaluation/README.md) to check loader selection, served identity and responses.

## Limits

An index or successful rename alone cannot establish that the loader resolves every tensor. Keep the known working checkpoint until the replacement passes the relevant probes.

## Decision

- [Stream checkpoint tensors into shards](../../adr/0309-bounded-output.md)
- [Stage FP8 and Nemotron beside their destinations](../../adr/0310-staging.md)
- [Write Qwen GEMM shards directly into the destination](../../adr/0311-gemm-output.md)
