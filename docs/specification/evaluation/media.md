# Review media inputs
[Evaluation](README.md) · [System specification](../README.md)

Use the [media probe](../../../runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py) to isolate image, audio and video request failures.

1. Confirm [service identity and the probe URL](text.md). Use the [authorized media command](../../agents/verify.md#human-gated-full-sweeps) with a fresh directory. Record the server image and audio dependencies alongside the output. See the [Nemotron comparison](../../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) for the two dependency conditions.
2. Check `ASSETS` and the recorded `source_urls`. The probe downloads all three files into `fixtures/` before sending requests. It reuses any nonempty file of the same name without checking its contents. A download, encoding or filesystem error can stop the run before a summary exists.
3. Check `multimodal_smoke.json` for the requested model, base URL, files and one result per input. Each request uses temperature 0, a 512-token limit and a 180-second timeout. A request exception records `error` and leaves the other probes eligible to run.

   | Fixture | Chat input | Script pass condition |
   |---|---|---|
   | `duck.jpg` | `image_url` with a JPEG data URL | Combined text contains `duck`, ignoring case. |
   | `voice-telephony-8khz.wav` | `input_audio` with base64 WAV data | Combined text contains a non-whitespace character. |
   | `sample_demo_1.mp4` | `video_url` with an MP4 data URL | Combined text contains a non-whitespace character. |

4. Recount true `ok` values and compare with `passed` and `total`. `extract_text` joins `reasoning_content`, `reasoning` and `content`. Inspect `raw_message.content` and `finish_reason` separately. A length stop with null content leaves no visible answer. Compare descriptions with the fixtures before claiming correctness. The [verdict decision](../../adr/0504-media-verdicts.md) explains this boundary.
5. Keep the JSON for review. The script renders `multimodal_smoke.md` from the same data and omits the raw message. Follow the [retention decision](../../adr/0503-retention.md).
