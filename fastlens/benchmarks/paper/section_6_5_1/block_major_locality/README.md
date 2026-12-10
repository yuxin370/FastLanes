# §6.5.1 — Historical Block-major locality (Figure 16)

This comparison used pre-release Block-major and tiled Image-major formats.
Release v1 supports Block-major containers only, so the old paired runner was
removed. Retained measurements keep their original format labels.

## Prepare and validate

Use the historical revision to reproduce the two-layout comparison. Current
release preparation is described in [the reference guide](../../REBUILDING_REFERENCES.md).

## Run and outputs

Regenerate the published plot with:

```bash
python -m fastlens.benchmarks.paper.section_6_5_1.block_major_locality.run plot
```

The retained data are documented in [results](../../results/README.md).
