# Holo4-27B comparison

K22 stays closer to the original Holo4-27B than the stock 4-bit pack does, in exchange for 2.1 GB and some speed. The [drift measurements](#drift-from-bf16) show a clear gap. The [task samples](#task-samples) and [pilots](#pilot-results) are too small to rank the packs at real work. See the [run index](README.md) for the source, files and recipe.

## Conditions

- Drift was measured in PyTorch on DGX Spark, before packing, on [55 conversations with 18,058 answer tokens](../../docs/specification/evaluation/drift.md). None of them was used for calibration.
- For the task samples, BF16 ran in Transformers on DGX Spark. The packs ran in Basalt 0.12.0 on one RTX 5090.
- The [source check](results/parity.json) covers 1,184 BF16 tensors and finite outputs on four records.
- The [calibration and test records](README.md#reproduce-a-build) contain private prompts, so this repository holds only the scores.

## Drift from BF16

Mean divergence per answer token with 95% intervals. Lower is closer. Percentages show how often a build prefers the same next token as BF16. The last column divides the stock drift by the K22 drift, resampling whole conversations 5,000 times.

| Answers about | Conversations | Stock NVFP4 | K22 | K28 | K22 is closer than stock by |
|---|---:|---:|---:|---:|---:|
| Screenshots | 24 | 0.0321 [0.0272, 0.0377] | 0.0062 [0.0057, 0.0069] | 0.0071 [0.0064, 0.0078] | 5.1× [4.3, 6.1] |
| Lists of window controls | 12 | 0.0431 [0.0284, 0.0606] | 0.0085 [0.0062, 0.0110] | 0.0094 [0.0065, 0.0127] | 5.1× [4.0, 6.4] |
| General text | 19 | 0.0234 [0.0174, 0.0317] | 0.0115 [0.0082, 0.0152] | 0.0103 [0.0073, 0.0140] | 2.0× [1.8, 2.4] |
| All | 55 | 0.0261 [0.0212, 0.0327] | 0.0100 [0.0075, 0.0124] | 0.0094 [0.0071, 0.0118] | 2.6× [2.3, 3.3] |
| Same next token, all | 55 | 95.27% | 97.08% | 97.20% | |

K22 is 1.14× closer than K28 on screenshots [1.04, 1.26]. K28 is closer on general text. Over all answers the interval between them includes no difference. A K22 variant with calibrated FP8 scales drifted 1.13× as far as K22 [1.04, 1.23]. The [saved scores](results/drift.json) include that variant and the totals per conversation.

## Task samples

Each build had one attempt per item. The [totals](results/tasks.json) also give click distance and box overlap.

| Test | BF16 | Stock NVFP4 | K22 | K28 |
|---|---:|---:|---:|---:|
| Synthetic screens: click, point, use controls | 35/36 | 34/36 | 36/36 | 36/36 |
| Synthetic screens, crowded layouts | 22/24 | 24/24 | 24/24 | 21/24 |
| GSM8K and MMLU-Pro computer science, no thinking | 28/32 | 23/32 | 26/32 | 25/32 |
| GSM8K and MMLU-Pro computer science, thinking | 27/32 | 28/32 | 28/32 | 30/32 |

A few items separate the builds, and some compressed packs score above BF16. Read that as noise. The screen tests were drawn by a script and use private prompts, so their scripts are not included.

## Speed

One `basalt-bench` run per pack on an RTX 5090 at a 546 W limit under Windows 11, with INT8 cache, 24,576 tokens of context and drafting on. The [raw figures](results/speed.json) include draft acceptance. K28 was not measured under these conditions.

| Tokens per second | Stock NVFP4 | K22 |
|---|---:|---:|
| Reading a 16K prompt | 12,491 | 10,676 |
| Writing structured output | 701 | 650 |
| Writing conversation | 233 | 218 |
| Writing prose | 177 | 169 |

K22 reads about 15% slower and writes 5–7% slower. Single runs cannot show variation.

## Pilot results

The [three Holo4-27B packs](README.md#identify-a-pack) differed on one of six simulated business tasks. Stock and K28 completed the operations task. K22 missed it. All three completed marketing. None completed either Ubuntu task. These small, fixed pilots do not establish which pack is better overall.

The [reviewed totals](results/pilot.json) cover one attempt per pack per selected task. Wins and losses compare each candidate with stock on the same task.

| Suite | Pack | Strict passes | Wins / losses | Invalid replies or actions | Model requests | Case time (s) | Model time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| AutomationBench | Stock NVFP4 | 2/6 | Reference | 3 | 72 | 615.5 | 592.6 |
| AutomationBench | K22 | 1/6 | 0 / 1 | 3 | 77 | 768.9 | 745.4 |
| AutomationBench | K28 | 2/6 | 0 / 0 | 4 | 72 | 809.7 | 787.7 |
| Offline OSWorld | Stock NVFP4 | 0/2 | Reference | 0 | 34 | 287.0 | 74.7 |
| Offline OSWorld | K22 | 0/2 | 0 / 0 | 0 | 40 | 335.7 | 104.6 |
| Offline OSWorld | K28 | 0/2 | 0 / 0 | 0 | 40 | 353.2 | 103.6 |

Times are sums for each pack within each suite, rounded to one decimal place. The JSON gives unrounded milliseconds and counts the packs that passed each task in table order below. An invalid reply or action counts as a miss. Different trajectories use different numbers of requests, so these times cannot measure throughput at equal work.

Two earlier OSWorld runs stopped on the first task without a grade. A diagnostic trace identified a screenshot service error. After bounding screenshot polling, we restarted the entire suite from the first task with the same revised procedure for all three packs. Only this complete run contributes to the table. K28 needed one extra screenshot read on the notification task. All six attempts verified offline operation, an unmet starting goal and a clean reset.

## Pilot conditions

Run each suite independently, one pack at a time in index order. Keep the task order, instructions, tool definitions, environment image, grading rules and limits fixed across packs. Use one fresh, isolated container per case, with external access disabled. Relay only the model requests to the local server.

| Setting | Value |
|---|---|
| Context and vision | 65,536 tokens, INT8 key/value cache, dynamic vision |
| Drafting and reuse | `--spec 1 --suffix-draft 0 --prompt-cache 0 --conversation-cache-mib 0` |
| Each model request | Greedy decoding, temperature 0, `top_p=1`, at most 2,048 output tokens, 120-second timeout |

Record each attempt's elapsed time, time spent on model requests and request count separately. Elapsed time includes case setup and teardown but excludes model loading. Desktop startup includes software emulation, so elapsed time alone cannot establish model speed.

## AutomationBench

Use [Zapier AutomationBench 1.0.6](https://github.com/zapier/AutomationBench/commit/6d210543b7a046f0f451c828cd2dadef774276eb). Its fixed inventory contains 600 distinct scored tasks, 100 per public domain, excluding simple tasks. Select the first task in each domain before scoring, in this order.

| Task ID | Simulated work |
|---|---|
| `sales.multi_hop_lookup` | Look up sales information across services |
| `marketing.social_engagement_response` | Respond to social engagement |
| `operations.asana_fire_drill` | Coordinate urgent work in Asana and Slack |
| `support.zendesk_sf_case_sync` | Synchronize Zendesk and Salesforce cases |
| `finance.invoice_email_extract` | Extract invoice data from email |
| `hr.offboarding_automation` | Coordinate employee offboarding |

Start a fresh `AutomationBenchEnv` with simulation seed 0. Keep the upstream prompt and API tools (`api_search`, `api_fetch`, `base64_encode`). Replace the command-line runner with a local client that blocks cloud helpers and disables retries and task replacement. Allow 40 replies, up to 32 tool calls per reply and 900 seconds per case.

Require every scored assertion to pass. The rubric excludes conditions that already hold and stay true. Losing one counts against the model. Record the fraction of scored assertions passed as diagnostic partial credit. An empty final answer, truncated reply or malformed tool call is a miss even if the assertions pass.

## OSWorld

Use two GNOME settings tasks from [this OSWorld revision](https://github.com/xlang-ai/OSWorld/tree/d8fa07996d58e6d0b88932502716d91b6feb3f6a/evaluation_examples/examples/os) in the order below. Offline eligibility for the other 366 tasks is unassessed.

| Task ID | Setup | Goal | Setting to check |
|---|---|---|---|
| `bedcedc4-4d72-425e-ad62-21960b11fe0d` | Set idle delay to 300 seconds | Disable screen dimming | `idle-dim` |
| `f9be0997-4b7c-45c5-b05c-4612b44a6118` | Enable notification banners | Enable Do Not Disturb | `show-banners` |

Check the Ubuntu archive SHA-256 against `b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712`. Verify the task definitions and extracted disk before each cold boot. Use QEMU software emulation, 4 GiB of guest memory and a fresh disposable overlay. Allow 900 seconds for startup and 600 for interaction within a 1,600-second case limit.

Verify offline operation, setup and an initially unmet goal. Require the graded setting to start at `true\n` and finish at exactly `false\n`, including the newline. Check the setting directly on completion or at the turn limit. Discard the overlay after grading.

The adapted interface supplies the instruction and a current 1920 × 1080 screenshot on each of at most 20 turns. Accept one JSON object per turn. The model may click one pixel (zero-based integer coordinates from the top left), press Super, Enter, Esc or Tab, type only the literal word `settings`, wait or finish. An invalid action ends the attempt as a miss, including extra actions, duplicate fields, generated code or out-of-bounds clicks. A prior change to the setting cannot override that miss.

If the screenshot service returns HTTP 500, 502 or 503, allow up to five more reads at 500 ms intervals inside the original deadline. Record those reads separately. Never replay a model request, action or grade. A missing valid frame stops the run.

## Paired scoring and limits

- Count strict successes out of **six per pack** for AutomationBench and **two per pack** for OSWorld. Require exactly one first attempt per pack and case, giving 18 and 6 planned attempts respectively. Never pool suites, drop misses or substitute retries.
- Pair each candidate with stock on the same case. A win means only the candidate passes. A loss means only stock passes. If both pass or both fail the task on valid attempts, the pair is a tie.
- A wrong answer or invalid model action stays in the denominator. A missing, duplicate, unexpected or out-of-order case, mismatched input, blocked helper, timeout, service failure or unverified isolation, grading or cleanup makes the suite incomplete. Withhold the comparison even if some attempts have scores.

These fixed cases can show differences on individual tasks only. They cannot establish a pack ranking, full benchmark scores or repeated-run variability. Stock is already quantized, so these pilots cannot measure quality retained relative to BF16. See [drift](#drift-from-bf16) for that. The [full text benchmark](../../docs/specification/evaluation/benchmark.md) uses a separate baseline and procedure.
