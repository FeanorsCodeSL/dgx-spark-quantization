# Contributing to DGX Spark Quantization

Search [existing issues](https://github.com/FeanorsCodeSL/dgx-spark-quantization/issues) before [opening a report](https://github.com/FeanorsCodeSL/dgx-spark-quantization/issues/new/choose). Follow the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities through the [security policy](SECURITY.md).

## Checking a change

For a recipe change, include the model revision, hardware, precision, memory use and how you checked the result. Keep model weights and private evaluation data outside Git. Follow the [project guide](README.md) for running recipes. Run `python -m pytest runs/nemotron-3-nano-omni-30b-a3b/recipes/test_module_classify.py` to check the quantization policy without loading a model.

## Submitting a change

Open a focused pull request from your fork against `main`. Use the [pull request template](.github/PULL_REQUEST_TEMPLATE.md) to describe what changes for users, how to verify it and any limitations.
