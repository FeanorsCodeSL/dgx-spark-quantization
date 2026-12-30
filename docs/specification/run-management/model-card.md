# Prepare a model card
[Run management](README.md) · [System specification](../README.md)

Use this local checklist before handing an [artifact](artifacts.md) to a publisher. Prepare the card as `README.md` inside the build directory.

## Flow

1. Inspect the complete directory, including hidden files. Compare `model.safetensors.index.json` → `weight_map` with the shard names. Stop for missing, empty, extra or temporary shards. Exclude credentials, environment files, private paths, caches, samples, test files, snapshots, symlinks to outside data and failed outputs. Inspect file contents as well as names.
2. Check `config.json`, `tokenizer.json`, `tokenizer_config.json`, any chat template, generation settings and model-specific processors or custom code. Compare `architectures` and `quantization_config` with the [recipe](../quantization/README.md) and [profile](card-profiles.md). Check required notices manually. Recipe completion does not certify the package.
3. Start with the matching YAML block. Check `license` against the base terms, `base_model` against the exact upstream ID, `base_model_relation: quantized` and `quantized_by` against the actual quantizer. Check language, library, pipeline, tags and inference setting. Separate the quantizer from the destination owner. Stop for placeholders, misleading attribution or unclear redistribution rights.
4. Parse the header from the artifact directory with the [optional PyYAML dependency](../../../requirements.txt). Inspect the result against the profile field by field.

   ```bash
   python -B - <<'PY'
   from pathlib import Path
   import yaml
   header, metadata, body = Path("README.md").read_text(encoding="utf-8").split("---", 2)
   assert not header.strip() and body.strip()
   print(yaml.safe_load(metadata))
   PY
   ```

5. Describe the method, preserved and removed features, loader, settings, hardware, evidence limits, base credits, notices and citation. Link the recipe and measured report at an accessible public revision. For bundled material, verify every relative link stays inside the package and resolves. Compare claims with the [recorded measurements](../evaluation/README.md) and check a visible answer using the [verification playbook](../../agents/verify.md) under its prerequisites.
6. Apply the [card contract](stories/card.md). Record missing proof and stop for mismatches. [Publication](publication.md) is a separate manual action.

## Limits

Parsing checks syntax only. A matching profile establishes neither shard contents nor successful loading. Consult [model card metadata](https://huggingface.co/docs/hub/model-cards#model-card-metadata) for service-specific fields.

## Decision

[One model per package](../../adr/0203-model-package.md) and [manual review](../../adr/0204-manual-release.md) govern these checks.
