import hashlib
from pathlib import Path

import torch
from fastlens.profiles.rgbnomore import TRAINING_PLS, VALIDATION
from fastlens.torch import DirectDctPipeline, TrainingPolicy

# The demo stores were converted in sorted order without shuffling.
mapping = Path("mapping.csv")
mapping.write_text(
    "planned_physical_position,virtual_pls_id,position_in_pls,galp_image_id,logical_sample_id,label\n"
    + "".join(f"{i},{i // 2},{i % 2},{i},image_{i}.jpg,{i}\n" for i in range(4))
)
policy = TrainingPolicy(
    mapping=mapping, seed=317, segment_images=2, segments_per_pool=2, model_classes=4,
    expected_mapping_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),
)


def features(batch):
    # Mean DC per component. This tiny classifier only checks the training path.
    y = batch.y[..., 0, 0].float().mean(dim=(2, 3))
    cbcr = batch.cbcr[..., 0, 0].float().mean(dim=(2, 3))
    return torch.cat([y, cbcr], dim=1)


def run(layout):
    manifest = Path(layout) / "manifest.bin"
    torch.manual_seed(317)
    model = torch.nn.Linear(3, 4).cuda()
    before = model.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    order = []
    with DirectDctPipeline(manifest, profile=TRAINING_PLS,
                           training=policy, batch_size=2) as pipe:
        for batch in pipe.start_epoch(1):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(features(batch)), batch.targets)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            order.extend(batch.global_image_ids)
    assert sorted(order) == [0, 1, 2, 3]
    assert not torch.equal(model.weight, before)
    model.eval()
    with torch.inference_mode(), DirectDctPipeline(
        manifest, profile=VALIDATION, batch_size=2
    ) as pipe:
        logits = torch.cat([model(features(b)) for b in pipe.start([[0, 1], [2, 3]])])
    assert tuple(logits.shape) == (4, 4) and torch.isfinite(logits).all()
    print(layout, "PLS order", order, "logits", list(logits.shape))
    return order, logits.cpu()


torch.testing.assert_close(run("block"), run("image"), rtol=0, atol=0)
print("Train and inference agree")
