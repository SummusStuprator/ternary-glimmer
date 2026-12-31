# Prompt packs

[Build the packs](../apptainer/README.md#prompt-packs) from [the registry](../configs/packs.yaml) with `scripts/build_packs.py`. Each pack contains jobs for the teacher. The local generator image copies them into `/opt/tg/packs`. The Krater definition expects a separate input selected by `PACKS_DIR`.

The generator writes `selfgen-*.jsonl` shards. Point the training launcher’s `ROWS_DIR` at those [generated token rows](../README.md#preparing-generated-rows). Keep the long-text corpus in a separate directory.

The pack files are excluded from this repository. Preserve `MANIFEST.json` and `ATTRIBUTION.md` from the build for source revisions, counts and license information.
