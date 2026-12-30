# Muse Glimmer 1.5 30B comparison

The tuned FITQ text model occupies **10.03 GB**. In the [DGX Spark pilot](#generated-answers) it answered **38 of 48** questions correctly versus **37 of 48** for the original. On the same Spark it decoded 4.83 times as fast by the median rate without drafting. See [RTX 5090](#rtx-5090) for desktop measurements. The [long-context checks](#matched-serving-checks) failed at 16,384 tokens and above. [Physical 12 GB support remains unverified](#interpretation).

## Conditions

Use the [pinned source and commands](README.md) with one NVIDIA GB10 (SM 12.1), Linux AArch64, Python 3.12.3, CUDA 13.0.88 and GCC 13.3.0. The [preflight](results/preflight.json) records the package versions, runtime digest, tokenizer, template and full shard hashes. Keep the [default process limits](../../docs/specification/runtime/memory-guard.md#limits) and monitor total host memory separately. GPU allocations in unified memory can exceed the memory charged to the process group. Do not sum those peaks.

The shard pilot uses driver 580.196.11 and 121 GiB visible unified memory. PyTorch warns that its supported range ends at SM 12.0. FITQ builds extensions for SM 12.1. The package check flags `nvidia-cusparselt-cu13==0.8.0` for the `manylinux2014_sbsa` wheel tag despite an AArch64 library. Transformers warns about the adapter’s `past_key_values` argument. These operations provide limited compatibility evidence for the pinned stack.

The first BF16 serving probes and conversion timing probe used a 2,400 MHz maximum graphics clock. The three hosts switched to 2,100 MHz during sensitivity batch 11 of 16, after 40 of the 48 BF16 responses. Both jobs continued running. Treat elapsed times and rates across that change as observations under different clock limits. The comparisons below use separate runs under the same 2,100 MHz ceiling.

## Measurements

### Full BF16 comparison

[Source checks](recipes/muse_parity.py) cover 12 shards and 1,436 indexed BF16 tensors. The empty checkpoint control fails before inference. The [positive run](results/preflight.json) compares all 202,048 final-position logits on prefixes of the same evaluation records. Both readers use BF16 scaled dot-product attention without a cache, seed 42, all 52 blocks, final normalization and the scaled, soft-capped output head.

| Input tokens | Transformers top token ID | FITQ top token ID | Maximum absolute error | Logit SHA-256 |
|---:|---:|---:|---:|---|
| 32 | 2,395 | 2,395 | 0 | Identical |
| 2,048 | 262 | 262 | 0 | Identical |
| 2,049 | 9,985 | 9,985 | 0 | Identical |

The combined check takes 432.41 seconds. Peak allocated CUDA memory is 60,038,921,216 bytes and the scope peak is 41,641,549,824 bytes. In a separate diagnostic, the vector at the last token also matches after each block and after final normalization, 53 comparisons per length. Its final logits have the same hashes as the combined check. The two processes use different loading paths, so the timings in `independent_check` cannot establish a speedup.

### Single-shard pilot

[Measurements](results/measurements.json) and [reproduction programs](results/spark-reproduction.md) compare FITQ 2.0.3 and 2.0.4 using the second shard and all 12 headers. The embedding and first two decoder blocks match Transformers element for element in all 18 BF16 comparisons. Neither block exercises global attention. The full-model result above applies to 2.0.4 only.

Both releases produce identical reconstructed matrices at five widths for each of two layer-zero projections. The test uses 1,024 calibration and 256 evaluation tokens per domain across seven domains, with disjoint sampled root IDs. It measures relative output error against the source, using one-sided rounding and seed 42. The key test uses all 256 rows. The feed-forward test covers the first 512 up-projection rows with the original gate.

| Measurement | 9.25G plan | 10G plan |
|---|---:|---:|
| Predicted GPU weights | 8.6139 GiB | 9.3130 GiB |
| Feed-forward groups below two bits | 24 of 104 | 0 of 104 |
| Normalized key error at the planned width | 1.8762% (FQ3) | 1.8762% (FQ3) |
| Gated up-projection error at the planned width | 15.4840% (FQ1.5) | 9.8667% (FQ2) |

Of six heuristic plans from 9G through 11G, 10G is the smallest with all feed-forward groups at two bits or above. The isolated gated error falls by 5.62 percentage points compared with 9.25G. Calibration can change the final allocation. First-use times include compilation.

### Conversion budget

The [10G plan and dry run](results/preflight.json) omit vision. The heuristic plan estimates 2.872 bits per retained weight, 30.6 GiB unified memory during conversion and 575.5 GB scratch on local NVMe. The [builder](../../docs/specification/quantization/fitq-muse.md#build) requires at least 675.5 GB free for this estimate. The dry run requests full Fisher sensitivity, two-sided rounding and 256 calibration rows of 2,048 tokens. The plan excludes an external assistant and serving buffers.

## Measured conversion

The [build record](results/build.json) separates the seven-row timing probe from the complete conversion. On a GB10 the raw build took **8 h 48 min** in the converter. The full command and integrity checks took 31,736 seconds. The timing probe had projected about 22 h 44 min before tuning. Use measured layer times for this run.

| Measure | Observed |
|---|---:|
| Indexed BF16 text weights, including the output head | 55,709,561,856 bytes |
| Four FITQ shards and manifest, as counted by the reader | 10,000,257,732 bytes |
| Complete text folder, 16 files | 10,028,869,788 bytes |
| Sampled drop in free NVMe space during conversion | 191,452,655,616 bytes |
| Conversion process group peak | 102,551,478,272 bytes |
| Minimum available host memory, sampled every 10 s | 33,750,556 KiB |

The complete folder is 28.87 MB over 10 decimal GB. The reader estimates 9.3127 GiB of text weights on GPU. Its 2.53 bits per weight describe the decoder blocks. Including the output head, embeddings and format overhead gives about 2.87 bits per stored text parameter.

FITQ finished 16 sensitivity batches in 12,529.5 seconds. The built-in outlier guard limited 1,714 gradient-energy spikes across 33 layers above 25 times the median. The final rounding pass used 524,319 active base tokens and 131,072 long-context tokens. The measured map assigned 1.75 bits to 12 of 416 projections, the gate and up projections in zero-based layers 3 and 45–49. These assignments differ from the heuristic pilot. The head uses FQ4 and the embedding uses row-wise INT8. All 836 payloads, 3,625,600 scales and nine sample decodes passed verification without errors.

## Scale tuning

A second Spark verified the same source, final-logit hashes, raw files and conversion records. It ran all 60 tuning steps and changed 416 row-scale tensors in a separate directory. FITQ reports 417 identical packed streams and zero size change. The tuned folder passes the same payload, scale and decode checks. The [build record](results/build.json) retains distinct weight hashes. The original conversion remains intact.

The tuning command took 5,306 seconds and FITQ reported a peak of 83.18 GiB GPU memory. About 7.55 GiB of host memory remained available at the lowest sample. Internal validation divergence fell from 0.09240 to 0.07883 at step 60. Selection uses a separate evaluation.

### Selection on held-out text

The tuned build (`healed`) won the [predefined comparison](../../docs/specification/quantization/fitq-muse.md#evidence) before the answer test. FITQ evaluated all 216,650 valid next-token positions across the same 84 documents. The 72 short and 12 long rows reached 4,096 and 10,504 tokens respectively. Neither evaluation raised an overlap warning.

| Measure | Raw | Tuned |
|---|---:|---:|
| Mean forward KL, lower is closer to BF16 | 0.36001 | 0.34356 |
| Perplexity on the text, BF16 10.43062 | 11.60179 | 10.37075 |
| Same most likely next token as BF16 | 83.14% | 83.63% |
| Changed predictions among 97,058 high-confidence positions | 2,168 | 1,885 |

The tuned model reduced divergence by 4.57% relative to raw. The 95% bootstrap interval for that reduction was 2.95% to 7.17% across 2,000 resamples. Lower perplexity on these documents alone cannot establish better answers.

## Original model serving

The [live checks](results/behavior.json) pass 11 of 14 cases on one GB10. All four short answers are correct. Both ordinary and streamed tool calls pass, including the follow-up answers after supplying tool results. The no-call control also passes.

Lightning serves one uncapped BF16 slot with GPU embeddings, `rht_int8_kv`, no drafter and no prefix cache. Its planner reports a 53,938.4 MiB serving peak at 65,536 tokens. This estimate covers its arena. NVIDIA's memory counter is unavailable on this device. The process group's 773,926,912-byte peak during the probes excludes some unified memory.

| Total budget | Input tokens | Generated tokens | Time to first token (s) | Decode (tokens/s) | Visible marker |
|---:|---:|---:|---:|---:|---|
| 2,048 | 1,792 | 256 | 1.48 | 4.7 | Missing |
| 4,096 | 3,840 | 187 | 3.01 | 4.6 | Correct |
| 16,384 | 16,128 | 85 | 12.72 | 4.4 | Correct |
| 32,768 | 32,512 | 256 | 27.58 | 4.1 | Missing |
| 65,536 | 65,280 | 256 | 64.86 | 3.6 | Missing |

Every prompt fits without input truncation. All three misses end at the 256-token generation limit with no visible text. The model generates private reasoning even with `enable_thinking=false`. The longest successful retrieval is 16,384 total budget tokens. One trial per length cannot establish a reliable cutoff.

## Matched serving checks

Device B is a second GB10 with the 2,100 MHz ceiling. It reproduced every BF16 probe outcome and token count. [Raw and tuned FITQ](results/behavior.json) both pass the same four visible answers, ordinary and streamed tools, replay and no-call control. All three builds pass 11/14 checks. Both FITQ builds retrieve the marker at 2,048 and 4,096 tokens. BF16 succeeds at 4,096 and 16,384.

| Total budget | BF16 marker | Both FITQ markers | BF16 tokens/s | Raw tokens/s | Tuned tokens/s |
|---:|---|---|---:|---:|---:|
| 2,048 | Missing | Correct | 4.4 | 20.4 | 20.3 |
| 4,096 | Correct | Correct | 4.4 | 19.8 | 19.8 |
| 16,384 | Correct | Missing | 4.1 | 17.6 | 17.5 |
| 32,768 | Missing | Missing | 3.9 | 15.3 | 15.3 |
| 65,536 | Missing | Missing | 3.4 | 12.2 | 12.1 |

Both FITQ builds reserve 65,536 tokens on one slot. Lightning reports 9,087.3 MiB peak for either build in an 11,264 MiB simulated arena with host embeddings, GPU layers, `rht_int8_kv` and no drafting. The host showed no change in pages swapped in or out during service. A Spark shares RAM across CPU and GPU. Its serving allocation cannot establish peak VRAM on a discrete GPU.

### Follow-up with more output room

In a separate diagnostic on device B, BF16 and both FITQ builds hit the 2,048-token generation limit at 16,384, 32,768 and 65,536 tokens. [Supplemental measurements](results/behavior.json) use `muse_probe.retrieval` and `check_reply` with `RESERVED=2048` in an isolated client process, the same request settings and the three total budgets. This shortens the filler by 1,792 tokens. The input changed, so the comparison cannot isolate the effect of output length alone.

## Assistant timing

On device A at 2,100 MHz, the matching [Meta DFlash2 assistant](README.md#identify-the-source) took 550 seconds to convert to FQ4. Its separate folder adds 1,543,203,711 bytes. [Verification](results/build.json) checked all 128 payloads, 320,512 scales, a sample decode and the exact target weight identity. Both runs used the tuned target, host embeddings, one slot and the same simulated 11 GiB arena limit.

| Same 14 checks | Without assistant | With assistant |
|---|---:|---:|
| Passed | 11 | 11 |
| Median decode rate (tokens/s) | 21.7 | 88.0 |
| Median first-token latency on the nine short requests (ms) | 175.8 | 188.5 |
| Generated tokens | 2,376 | 2,098 |
| Sum of request times (s) | 216.3 | 121.8 |
| Planned serving peak (MiB) | 9,087.3 | 10,579.5 |

The server accepted 1,589 of 5,663 proposed tokens (28.1%). Lightning also mapped 206,897,152 bytes of codebooks in host memory. Neither run showed paging. The same three long prompts failed. [Per-request measurements](results/behavior.json) show that reply lengths varied and one replay input changed with the preceding output. Median decode rate rose 4.1 times. Total request time fell 44% including prompt processing. Neither result predicts the speed of another GPU or workload. The answer comparison below disables drafting for both models.

## Generated answers

The [paired results](results/paired.json) compare the original with the selected tuned build on the same GB10 at a 2,100 MHz ceiling, without drafting. Both received the same 5,417 input tokens across 48 questions.

| Task | BF16 correct | Tuned correct | BF16 length stops | Tuned length stops |
|---|---:|---:|---:|---:|
| GSM8K | 13/16 | 14/16 | 0 | 1 |
| IFEval strict | 9/16 | 9/16 | 7 | 7 |
| MMLU-Pro computer science | 15/16 | 15/16 | 1 | 1 |
| Total | 37/48 | 38/48 | 8 | 9 |

The tuned build gained one math answer. One instruction-following answer improved and another regressed. Each length stop used 2,048 output tokens and scored zero. The original left four of those answers empty and four unfinished. The tuned build left three empty and six unfinished. The strict math scorer rejected one numerically equivalent answer from both models, `5.00` for `5`. The frozen rule compares the final number as text after removing thousands separators and an optional final period. BF16 also gave two different numerical values. All scores above retain the original rule.

| On device B | BF16 | Tuned FITQ |
|---|---:|---:|
| Equal-weight mean | 77.08% | 79.17% |
| Generated tokens | 42,937 | 42,540 |
| Median decode rate (tokens/s) | 4.50 | 21.75 |
| Suite duration | 2 h 39 min 37 s | 33 min 26 s |

The tuned build decoded 4.83 times as fast by the median rate. The reference used GPU embeddings and an uncapped arena. The tuned run used host embeddings and the 11 GiB cap. This compares the two serving configurations.

The [frozen pilot](../../docs/specification/evaluation/fitq-muse.md) selected 16 questions per task. The normalized text screen against the 3,211 calibration and 288 evaluation records skipped no questions. It cannot detect all paraphrases or training overlap. The original run on device A took 2 h 30 min 55 s across a clock change, with a median rate of 4.8 tokens/s. Device B reproduced all 48 original choices and token counts. Comparing either original run with the candidate produced identical outcomes and scores.

## RTX 5090

The [Windows comparison](README.md#compare-on-windows) uses one GeForce RTX 5090 on Windows 11 with the [tuned target and paired DFlash2 assistant](results/build.json). The Lightning v0.92.1 build targets SM 12.0 with CUDA 13.5.79, MSVC 19.52 and Rust 1.100.1. One slot has a 65,536-token budget and a 20 GiB planner cap. Embeddings and assistant codebooks stay on the GPU. Prefix caching, vision and host state offload are disabled.

### Single-request speed

[llama-benchy 0.4.0](https://github.com/eugr/llama-benchy) sent five sequential requests per input size with the default book input and local tokenizer. All 20 returned 256 tokens each. Rates show mean ± standard deviation with generation latency correction. First-token delay is the client mean.

| Input tokens | Prompt tokens/s | Generated tokens/s | First-token delay (ms) |
|---:|---:|---:|---:|
| 512 | 7,634 ± 77 | 369.1 ± 93.9 | 104 |
| 2,048 | 7,539 ± 40 | 299.7 ± 83.4 | 311 |
| 8,192 | 6,514 ± 18 | 313.1 ± 103.9 | 1,300 |
| 32,768 | 5,070 ± 17 | 184.4 ± 6.6 | 6,520 |

The client used streamed token counts and interpolated timestamps, so one-second peaks are unreliable. During the latter part of the test the monitor sampled 17,169 MiB in use across the whole GPU, including desktop applications. The server estimated a peak of 13,341.8 MiB for the selected settings. The speed test leaves the model's peak memory use and retrieval accuracy unmeasured.

### Full benchmark comparison

All **16,533** examples matched the six archived builds by document, prompt and answer hashes, task versions and counts. Scores are percentages. GSM8K uses each build’s original stopping rules. ARC reports both total likelihood and likelihood normalized by the number of characters in the choice. The two ARC columns score the same 1,172 questions.

| Build | GSM8K strict | GSM8K flexible | MMLU | ARC | ARC normalized |
|---|---:|---:|---:|---:|---:|
| **Muse tuned FITQ** | **79.38** | **79.38** | **80.10** | **58.70** | **62.97** |
| Qwen BF16 | 94.47 | 94.47 | 83.41 | 54.78 | 56.48 |
| Qwen FP8 | 94.47 | 94.39 | 83.32 | 55.29 | 57.08 |
| Qwen AWQ | 93.86 | 94.16 | 80.68 | 56.48 | 56.06 |
| Nemotron BF16 | 79.00 | 90.90 | 71.50 | 52.39 | 56.31 |
| Nemotron NVFP4 | 75.89 | 89.92 | 71.24 | 52.30 | 54.01 |
| Nemotron AWQ | 79.83 | 88.93 | 69.04 | 52.47 | 55.89 |

The [desktop record](results/rtx-5090.json) contains individual speed measurements, the original and diagnostic math scores, MMLU results by subject, both ARC scores, standard errors and task hashes. See the [Windows commands](results/rtx-5090.md), [Qwen evidence](../qwen3.6-35b-distill/results/) and [Nemotron evidence](../nemotron-3-nano-omni-30b-a3b/results/).

### Task scoring

The [five-shot GSM8K chat test](../../docs/specification/evaluation/benchmark.md) counted **1,047 of 1,319 correct (79.38%)** under both [strict and flexible extraction](../../docs/specification/evaluation/results.md). It returned 224 blank visible answers. All counted as incorrect.

We replayed those 224 prompts directly against the server with the original stop settings. In that replay 193 ended with a stop and no visible text, seven ran out of tokens without visible text and 24 returned visible text. Generation can vary between runs even with the same prompt and temperature.

A **separate diagnostic** removed only `Question:` from the stop list. The [full rerun](results/rtx-5090.md#speed-and-generation) used identical messages for all 1,319 questions and kept the 1,024-token generation limit. It scored **1,249 of 1,319 (94.69%)** under both filters. Blank replies fell to 19. Of the original 224 blanks, 201 became correct. Three other misses became correct and two earlier correct answers became wrong under the strict filter. This is evidence that the stop rule matters for Muse. Only the original run appears in the historical comparison.

For MMLU and ARC-Challenge, the [zero-shot procedure](../../docs/specification/evaluation/fitq-muse.md#score-multiple-choice) scores every token of every choice without a chat template. [Only the target supplies those probabilities](../../docs/specification/runtime/fitq-muse.md#score-raw-prefixes). Keep these tests separate from the [paired Spark pilot](#generated-answers). The [Qwen](../qwen3.6-35b-distill/REPORT.md) and [Nemotron](../nemotron-3-nano-omni-30b-a3b/REPORT.md) runs use different models, tokenizers, hardware and serving software. Without a [matched full Muse BF16 run](../../docs/adr/0502-baseline.md), these scores cannot measure the effect of compression.

MMLU scored 11,248 of 14,042 across 57 subjects. ARC answered 688 of 1,172 by total likelihood and 738 after normalization. In the [three raw probes](results/rtx-5090.md#multiple-choice) the same greedy tokens won as on the ordinary server. The largest absolute difference across 15 stock log probabilities was below 0.00000017. Independent double-precision normalization agreed within 2 × 10⁻¹⁵, including the least likely token. The scoring server rejected malformed token IDs and returned zero cached tokens and zero draft proposals.

## Interpretation

- **Tuning helped on held-out text.** It reduced divergence and perplexity at the same size. Only the tuned build entered the paired answer test. The pilot cannot isolate how tuning affected those answers.
- **The observed mean cleared the 98% target.** The tuned score was 102.70% of the original. The 95% interval was 94.59% to 113.51%. The difference was +2.08 percentage points, with a 95% interval from −4.17 to +10.42 points. These intervals use 10,000 paired resamples within tasks. One answer changes retention by 2.70 points. This pilot establishes neither a quality improvement nor a 98% lower bound across the full benchmarks.
- **Short answers and tools worked in the tested cases.** The assistant improved decode speed on device A. The 48-question comparison excludes the assistant.
- **Retrieval at 65,536 tokens failed.** The server accepted 65,280 input tokens and generated 256 more. The requested marker was missing. The longest successful FITQ retrieval in this ladder was 4,096 total budget tokens.
- **A physical 12 GB card remains untested.** The simulation fit both modes in the planner. Repeat the [live checks](../../docs/specification/runtime/fitq-muse.md#read-the-evidence) on the intended card and measure peak VRAM, host memory, paging, placement, token counts and visible answers before claiming support.

[Local card](README.md#local-card) · [Run index](README.md)
