# Triage classifications

Classify local findings in the [plans directory](issue-tracker.md#plans). Link each finding to the owning capability via the [implementation map](../specification/implementation.md). These local fields create no remote labels.

| Classification | Local fields | Entry point |
|---|---|---|
| `bug` | `Lane: Bug`, `Status: Next` | Start `/bug` for a reproducible defect. Capture the failing behavior before fixing it. |
| `design` | `Lane: Design`, `Status: Next` | Start `/investigate` for open decisions or `/execute` for agreed work. |
| `free` | `Lane: Free`, `Status: Next` | Make a bounded reversible change directly and run the narrowest relevant check. |
| `needs-info` | Keep the known lane or use `Lane: Unassigned`, `Status: Waiting on someone` | Record the missing input and who can provide it. Reclassify when it arrives. |
| `wontfix` | Keep the known lane or use `Lane: Unassigned`, `Status: Done` | Record the reason for declining the change. Do not schedule implementation. |
