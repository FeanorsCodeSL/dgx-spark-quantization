# References

Question → the material that answers it.

| Question | Material |
|---|---|
| What does a term mean? | [Glossary](../../GLOSSARY.md) |
| Why does the system behave as it does? | [Decision records](../adr/README.md) |
| Which model reports contain the measurements? | [Qwen](../../runs/qwen3.6-35b-distill/REPORT.md) and [Nemotron](../../runs/nemotron-3-nano-omni-30b-a3b/REPORT.md) |
| Which packages need exact versions? | [Dependencies](../../requirements.txt) and [setup](engineering/README.md#conventions) |
| Where are the build-specific credits, IDs and notices? | [Card profiles](run-management/card-profiles.md) |
| How do I review or publish an artifact? | [Card review](run-management/model-card.md) and [manual publication](run-management/publication.md) |
| Which formats inform these conversions? | [Lin et al. on AWQ](https://arxiv.org/abs/2306.00978), [casper-hansen’s AutoAWQ](https://github.com/casper-hansen/AutoAWQ), [QuantTrio GEMM](https://huggingface.co/QuantTrio/Qwen3.6-35B-A3B-AWQ), [compressed-tensors](https://github.com/vllm-project/compressed-tensors), [LLM Compressor](https://github.com/vllm-project/llm-compressor), [Nemotron LM reference](https://huggingface.co/stelterlab/NVIDIA-Nemotron-3-Nano-30B-A3B-AWQ) |
| Which flags select each build? | [Model arguments](runtime/model-arguments.md) |
| How can I check the memory limit? | [Scope limits](runtime/memory-guard.md#check-the-scope) |
| Which projects support serving and evaluation? | [vLLM](https://github.com/vllm-project/vllm), [eugr's DGX Spark image](https://github.com/eugr/spark-vllm-docker) and [EleutherAI's evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness) |
| Who provides the source models? | [Qwen team](https://huggingface.co/Qwen), [lordx64](https://huggingface.co/lordx64) for the reasoning distill and [NVIDIA](https://huggingface.co/nvidia) for Nemotron Omni |
| Where do I find the documentation check? | [Enforcement](../DOCUMENTATION_GOVERNANCE.md#enforcement) and [Gate 1](../agents/verify.md#gate-1-deterministic-checks-reference) |

## Shared engineering rules

The maintainers' shared engineering, testing and host rules live in the private `feanors-dev-environment` repository at commit `b2278a9443f86343c0b3b2cfc34d6a2393f7c113`. Contributors need only [Engineering](engineering/README.md) and the [verification playbook](../agents/verify.md).
