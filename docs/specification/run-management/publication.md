# Publish manually
[Run management](README.md) · [System specification](../README.md)

Use this procedure only for an explicitly authorized release. Each create, upload, visibility change, card update or collection edit requires authorization for that action and destination. The account holder handles authentication manually.

## Flow

1. Complete [local review](model-card.md). Confirm the exact destination, owner, visibility and storage budget. For the two [Qwen profiles](card-profiles.md#qwen-lineage), pair each target with the local directory named after its repository. Check each separately. Never upload an entire run.
2. Check the [Hub CLI dependency](../../../requirements.txt), `hf repos create --help` and `hf upload --help`. The examples follow `huggingface_hub` 2.7.0 CLI help. Verify installed syntax and [upload guidance](https://huggingface.co/docs/huggingface_hub/guides/upload) before selecting folder transfer and resume options.
3. The owner selects a [personal](https://huggingface.co/join) or [organization](https://huggingface.co/organizations/new) namespace, configures [write access](https://huggingface.co/settings/tokens), signs in interactively with `hf auth login` and checks `hf auth whoami`. Never include a token in a command, card or proof.
4. Set `repo` to the approved `owner/name` and `artifact` to the verified absolute directory. For a new private destination only, use `hf repos create "${repo:?}" --type model --private` or [create it manually](https://huggingface.co/new). For an existing destination, inspect its contents and confirm update authorization. Stop for unexpected files or visibility.
5. For a full transfer run `hf upload "${repo:?}" "${artifact:?}" . --repo-type model`. Inspect the target after transfer. For a card-only correction use `hf upload "${repo:?}" "${artifact:?}/README.md" README.md --repo-type model` or edit the card in the authorized web interface.
6. Inspect the rendered card, source relation, license, attribution, revision, files and shard inventory. Check the base page for the quantization link. Verify the exact released revision with [Runtime](../runtime/README.md) and [Evaluation](../evaluation/README.md) only under separate authorization for downloads and live testing.
7. For approved grouping, [create a collection](https://huggingface.co/new-collection) with the base and each sibling, a descriptive title and a link to the comparison report.

## Limits

After interruption, inspect partial commits and confirm the same source, destination and authorization before resuming with the same command if supported. For a 401 the owner checks identity and scope. For a 413 review large-folder support in the installed client. For raw YAML or absent source links, repeat card review before a separate correction. For processor or version errors, check the selected profile, saved config and loader compatibility. Neither rendering nor discovery proves inference.

## Decision

[Manual release review](../../adr/0204-manual-release.md) separates preparation from a remote change.
