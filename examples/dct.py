from pathlib import Path

import torch
from fastlens.profiles.rgb import IMAGENET_224
from fastlens.profiles.rgbnomore import VALIDATION
from fastlens.torch import DirectDctReader

readers = [DirectDctReader(Path(d) / "manifest.bin") for d in ("block", "image")]
ids = [3, 0, 3, 1]
transforms = [{"crop": (32, 32, 448, 448), "horizontal_flip": i == 1}
              for i in range(len(ids))]


def read_dct(reader, coefficients):
    batch = reader.read(ids, VALIDATION, coefficients=coefficients, transforms=transforms)
    assert list(batch.sample_ids) == ids
    assert batch.y.is_cuda and batch.cbcr.is_cuda
    assert tuple(batch.y.shape) == (4, 1, 28, 28, 8, 8)
    assert tuple(batch.cbcr.shape) == (4, 2, 14, 14, 8, 8)
    return batch.y.cpu(), batch.cbcr.cpu()


full = read_dct(readers[0], None)
selected = read_dct(readers[0], [5, 0, 2])
torch.testing.assert_close(full, read_dct(readers[1], None), rtol=0, atol=0)
torch.testing.assert_close(selected, read_dct(readers[1], [5, 0, 2]), rtol=0, atol=0)
assert not torch.equal(full[0], selected[0])
print("DCT exact across layouts", list(full[0].shape), list(full[1].shape))

with readers[1].iter_batches([[0, 1], [2, 3]], profile=VALIDATION) as batches:
    assert [list(batch.sample_ids) for batch in batches] == [[0, 1], [2, 3]]

rgb = readers[0].read([0, 1], IMAGENET_224).projected
assert rgb.is_cuda and rgb.dtype == torch.float32
assert tuple(rgb.shape) == (2, 3, 224, 224)
print("RGB", list(rgb.shape), rgb.dtype)

# Read on the current stream, then use the tensors on a second stream.
batch = readers[1].read(ids, VALIDATION, transforms=transforms)
y = batch.y
consumer = torch.cuda.Stream(device=y.device)
batch.record_stream(consumer)
with torch.cuda.stream(consumer):
    copied = y.clone()
del y, batch
torch.cuda.current_stream().wait_stream(consumer)
torch.testing.assert_close(copied.cpu(), full[0], rtol=0, atol=0)
print("Cross-stream Y matches")
