# Binary test vectors

The [release v1 fixtures](../../tests/fixtures/formats/release-v1) contain native
output for the four [bundled photographs](../../data/example-jpegs), in filename
order, with two partitions containing three and one images. The manifest,
container directory, JPEG configuration and geometry all use release v1.
`expected.json` records decoded header fields and section sizes.

```bash
python -B -m unittest fastlens.tests.test_binary_spec fastlens.tests.test_container -v
```

The independent specification test reads offsets from the normative Markdown
tables and verifies section sizes and CRCs with a bitwise reference. Native tests
compare JPEG configuration against the source images and validate rank/select.
CLI integration verifies every DCT coefficient against source JPEGs.

To generate a fresh store:

```bash
python -m fastlens convert fastlens/data/example-jpegs \
  --output "$HOME/tmp/fastlens-release-v1" --partition-images 3 --verify full
```

Source-order hashes depend on canonical absolute source paths. Relocation does
not change an existing store's hashes. `source.jpg` is a separate synthetic
16×16 gradient JPEG used by integration tests.
