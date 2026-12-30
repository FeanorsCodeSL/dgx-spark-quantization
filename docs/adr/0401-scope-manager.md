# Choose the scope manager before launch

The guard probes the user manager first and requests a privileged system scope only if that probe fails. This keeps the command inside a scope on hosts without an available user manager. A failure after selecting a manager ends the attempt without an unguarded retry.

Governs [Runtime](../specification/runtime/README.md), [Memory guard](../specification/runtime/memory-guard.md) and [`tools/run_under_memcap.sh`](../../tools/run_under_memcap.sh).
