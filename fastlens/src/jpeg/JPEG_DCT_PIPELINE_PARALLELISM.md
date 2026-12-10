# JPEG-DCT pipeline parallelism

The JPEG-DCT writer exposes independent controls for work that occurs in
different pipeline phases:

- `--layout-threads`: dataset-wide JPEG layout scan.
- `--shard-decode-threads`: coefficient decoding inside one active shard.
- `--shard-workers`: shards processed concurrently.
- `--encoding-workers-per-shard`: generic FastLanes rowgroup encoders used by
  one shard.
- `--verify-workers`: coefficient-exact verifier workers, partitioned at
  manifest shard boundaries.

`--threads N` sets both
layout and shard-decode threads. Combining it with a different explicit
`--layout-threads` or `--shard-decode-threads` value is an error; values are
never silently normalized.

Layout scan completes before shard processing starts. Within each shard,
coefficient decode and FastLanes encoding are sequential phases, so their
thread counts do not multiply. The writer enforces both
`layout_threads <= 256` and
`shard_workers * max(shard_decode_threads, encoding_workers_per_shard) <= 256`
before publishing output. The exact verifier has a separate hard maximum of
32 workers. All phases join their workers and propagate failures before the
store is published.

Partition assignment and output are deterministic for the same ordered source
JPEGs and writer options. Partition paths are `partitions/NNNNNN.container`;
the manifest binds them to the canonical source-path order. Thread counts do
not change the data format.

Choose the total thread budget for the available CPU and memory capacity.
The [Converter guide](../../docs/guides/CONVERSION.md#verification-and-parallelism)
describes the public preparation defaults and memory tradeoffs.
