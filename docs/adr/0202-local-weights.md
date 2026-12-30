# Keep local weights under artifacts

Model outputs can occupy tens of GiB. Keep transient weights together under a single ignored root with a tracked marker. Scattering outputs among runs would complicate discovery and require per-run exclusions.

Governs [Run management](../specification/run-management/README.md), [Place build outputs](../specification/run-management/artifacts.md) and [output marker](../../artifacts/README.md) and [ignore rules](../../.gitignore).
