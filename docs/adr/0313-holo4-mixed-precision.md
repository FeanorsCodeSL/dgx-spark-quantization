# Keep the most sensitive Holo4 layers at 8 bits

The stock NVFP4 pack stores every MLP layer at 4 bits. Measuring each layer alone shows that the gain from 8 bits concentrates in the later middle of the model. The top 22 layers hold 79% of the positive gain on screenshots and 73% of the gain on screenshots plus general text. Keeping them at FP8 adds 2.1 GB to the stock pack and leaves the other 42 to GPTQ calibration.

The ranking adds the screenshot and general text gains. It excludes window controls because the probe cut those records before the replies. Scaling FP8 by the largest weight replaced a calibrated error-minimizing scale, which drifted 1.13 times as far overall. K28 keeps six more layers at FP8. It is closer on general text but further on screenshots and 0.7 GB larger, so K22 is the published build.

Governs [Quantization](../specification/quantization/README.md), [Convert Holo4-27B for Basalt](../specification/quantization/holo4-basalt.md) and [holo4_sensitivity.py](../../runs/holo4-27b/recipes/holo4_sensitivity.py), [holo4_quantize.py](../../runs/holo4-27b/recipes/holo4_quantize.py), [holo4_pack_basalt.py](../../runs/holo4-27b/recipes/holo4_pack_basalt.py).
