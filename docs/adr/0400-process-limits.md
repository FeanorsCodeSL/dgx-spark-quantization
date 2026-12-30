# Limit memory inside a systemd scope

DGX Spark shares memory between CPU and GPU. Unbounded allocations stalled the host during FP8 conversion. The guard requests memory accounting, reclaim at 100G and a 112G ceiling to leave host headroom. It disables swap to avoid paging under pressure and lifts the scope task ceiling because PyTorch threads can hit it. The user scope rejected `OOMScoreAdjust=1000`, so the guard omits it and refuses to proceed without `systemd-run`.

Governs [Runtime](../specification/runtime/README.md), [Memory guard](../specification/runtime/memory-guard.md) and [`tools/run_under_memcap.sh`](../../tools/run_under_memcap.sh).
