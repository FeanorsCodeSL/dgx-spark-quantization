# Run a command with memory limits
[Runtime](README.md) · [System specification](../README.md)

Use [the guard](../../../tools/run_under_memcap.sh) on Linux with systemd and cgroup v2 for weight-loading inspection and full conversion. It requests limits for one process group, including child processes.

## Flow

1. Confirm the [host and authorization requirements](../../agents/verify.md#human-gated-full-sweeps). Check the scope below before committing resources. Verify the input and fresh output paths for the [selected recipe](../quantization/README.md).
2. Run `bash tools/run_under_memcap.sh <command> [args...]` from the repository root. Supply the executable and each argument separately. For example, `MEMORY_MAX=64G MEMORY_HIGH=56G bash tools/run_under_memcap.sh /usr/bin/true` requests smaller limits for one harmless invocation. Use the actual recipe environment and interpreter for conversion.
3. The wrapper requires `systemd-run`. If `systemctl --user show` succeeds, it replaces itself with `systemd-run --user --scope --collect`. If the probe fails, it invokes `sudo systemd-run --scope --collect` instead. This path can prompt, change the environment and run the command as root. Stop if that privilege or the resulting paths are unsuitable.
4. Both paths pass `-p MemoryAccounting=yes`, the four property assignments below with `-p`, then the original command and arguments. The wrapper makes no further attempt if scope creation or the command fails. Check the exit status and recipe output before using any files.

## Limits

Unset or empty variables select these defaults. The script forwards nonempty values without validating them.

| Environment variable | Scope property | Default | Effect requested |
|---|---|---|---|
| `MEMORY_HIGH` | `MemoryHigh` | `100G` | Reclaim memory and throttle allocation under pressure. |
| `MEMORY_MAX` | `MemoryMax` | `112G` | Enforce a hard ceiling. An allocation can trigger an out-of-memory kill. |
| `MEMORY_SWAP_MAX` | `MemorySwapMax` | `0` | Prevent the scope from swapping. |
| `TASKS_MAX` | `TasksMax` | `infinity` | Leave the scope without its own task ceiling. |

The guard does not check controller delegation, parent limits or available memory. A recipe's own resident-memory check can also stop it. A vLLM allocation setting does not protect a conversion.

## Check refusal

On a host without `systemd-run`, run `bash tools/run_under_memcap.sh true`. Require a refusal on stderr and exit 1. This checks the missing executable branch only.

## Check the scope

On an authorized Linux host, run this bounded command with the default values. It reads its own cgroup v2 path and the kernel's values in the same scope.

```bash
MEMORY_MAX=112G MEMORY_HIGH=100G MEMORY_SWAP_MAX=0 TASKS_MAX=infinity \
  bash tools/run_under_memcap.sh bash -eu -c '
    group=$(sed -n "s/^0:://p" /proc/self/cgroup)
    test -n "$group"
    cd "/sys/fs/cgroup$group"
    printf "%s\n" "$group"
    cat memory.max memory.high memory.swap.max pids.max
  '
```

Require exit zero, a scope path and, in order, `120259084288`, `107374182400`, `0` and `max`. Stop on missing files or unexpected values. This check reads configuration without stressing the host.

## Decisions

See [process limits](../../adr/0400-process-limits.md) and [scope manager selection](../../adr/0401-scope-manager.md).
