# Separate media request checks from answer quality

The media probe checks whether each input type reaches a text response. The image has a known object, so the probe checks for its name. For audio and video it checks only that text exists. Keep the raw message for separate review because reasoning can satisfy the check while the final answer stays empty. Record audio decoder dependencies because the [two runs](../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) give different audio outcomes under different serving conditions.

Governs [Evaluation](../specification/evaluation/README.md), [media review](../specification/evaluation/media.md) and the [probe](../../runs/nemotron-3-nano-omni-30b-a3b/recipes/multimodal_smoke.py).
