"""Compare normalized RGB delivery, pretrained inference and fine-tuning on the same JPEGs."""

import argparse
import json
import math
import statistics
import time
from contextlib import ExitStack, nullcontext
from itertools import islice
from pathlib import Path

import torch
from torchvision import models

from fastlens.profiles.rgb import IMAGENET_224
from fastlens.torch import DirectDctPipeline


def dali_reader(paths, batch_size, threads, roi, hw_decoder_load):
    from nvidia.dali import fn, pipeline_def, types

    @pipeline_def
    def graph():
        encoded, ids = fn.readers.file(
            files=paths, labels=list(range(len(paths))), random_shuffle=False, pad_last_batch=True
        )
        options = dict(
            device="mixed", output_type=types.RGB, adjust_orientation=False,
            hw_decoder_load=hw_decoder_load, hybrid_huffman_threshold=1_000_000,
        )
        if roi:
            # Retain the resize filter's halo and align to a 4:2:0 MCU.
            pixels = fn.decoders.image_slice(
                encoded, axis_names="HW", start=[16, 16], shape=[480, 480], **options
            )
        else:
            pixels = fn.decoders.image(encoded, **options)
        pixels = fn.resize(
            pixels, device="gpu", resize_shorter=240 if roi else 256,
            interp_type=types.INTERP_LINEAR, antialias=True,
        )
        return fn.crop_mirror_normalize(
            pixels, device="gpu", dtype=types.FLOAT, output_layout="CHW", crop=(224, 224),
            mean=[255 * x for x in (0.485, 0.456, 0.406)],
            std=[255 * x for x in (0.229, 0.224, 0.225)],
        ), ids

    pipe = graph(
        batch_size=batch_size, num_threads=threads, device_id=torch.cuda.current_device(),
        prefetch_queue_depth=2, exec_dynamic=True,
    )
    pipe.build()

    def batches(check_order):
        stream = torch.cuda.current_stream()
        for first in range(0, len(paths), batch_size):
            images, ids = pipe.run(stream)
            n = min(batch_size, len(paths) - first)
            if check_order or first == 0 or first + n == len(paths):
                if ids.as_array().reshape(-1)[:n].tolist() != list(range(first, first + n)):
                    raise ValueError("DALI sample order mismatch")
            yield torch.from_dlpack(images.as_tensor())[:n]

    return batches


def fastlens_reader(stack, manifest, size, batch_size):
    pipe = stack.enter_context(DirectDctPipeline(manifest, profile=IMAGENET_224, batch_size=batch_size))
    schedule = [range(i, min(i + 1024, size)) for i in range(0, size, 1024)]

    def batches(check_order):
        first = 0
        for batch in pipe.start(schedule):
            images = batch.projected
            if check_order or first == 0 or first + len(images) == size:
                if batch.sample_ids != list(range(first, first + len(images))):
                    raise ValueError("FastLens sample order mismatch")
            first += len(images)
            yield images

    return batches


def labels_for(paths):
    # torchvision uses lexicographic WNID order, not the original ILSVRC numeric IDs.
    root = Path(paths[0]).parent.parent
    classes = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("n"))
    if len(classes) != 1000:
        raise ValueError("expected an ImageNet-1K split with one directory per WNID")
    indices = {name: i for i, name in enumerate(classes)}
    return torch.tensor([indices[Path(p).parent.name] for p in paths], device="cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--paths", type=Path, help="JPEG paths in manifest image-ID order")
    parser.add_argument("--pipeline", choices=["fastlens", "dali", "dali-roi"], default="fastlens")
    parser.add_argument("--mode", choices=["input", "inference", "finetune"], default="inference")
    parser.add_argument("--model", choices=["vit_b_16", "mobilenet_v2"], default="vit_b_16")
    parser.add_argument("--precision", choices=["fp32", "bf16"], help="default FP32 inference, BF16 fine-tuning")
    parser.add_argument("--images", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8, help="DALI CPU threads")
    parser.add_argument("--hw-decoder-load", type=float, default=0.65, help="DALI hardware JPEG decoder fraction")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or (args.images is not None and args.images < 1):
        parser.error("repeats and images must be positive")
    if args.batch_size < 1 or 1024 % args.batch_size:
        parser.error("batch size must divide the 1024-image preparation batch")
    with (args.paths or args.manifest.parent / "source_paths.txt").open() as f:
        paths = [line.strip() for line in islice(f, args.images)]
    if not paths or (args.images is not None and len(paths) != args.images):
        parser.error("JPEG list does not cover the requested images")

    train = args.mode == "finetune"
    precision = args.precision or ("bf16" if train else "fp32")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = None
    if args.mode != "input":
        labels = labels_for(paths)
        weights = models.get_model_weights(args.model).IMAGENET1K_V1
        model = models.get_model(args.model, weights=weights).cuda().train(train)
        if train:
            state = weights.get_state_dict(progress=False, check_hash=True, weights_only=True)

    with ExitStack() as stack:
        if args.pipeline == "fastlens":
            batches = fastlens_reader(stack, args.manifest, len(paths), args.batch_size)
        else:
            batches = dali_reader(paths, args.batch_size, args.threads, args.pipeline == "dali-roi", args.hw_decoder_load)
        rates = []
        for trial in range(args.repeats + 1):
            if train:
                torch.manual_seed(42)
                model.load_state_dict(state)
                optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
            correct = torch.zeros((), device="cuda", dtype=torch.long)
            count = 0
            torch.cuda.synchronize()
            started = time.perf_counter()
            # Only inference can cache casts across batches. Training must exit
            # the outermost autocast context before each optimizer update.
            inference_cast = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if not train and precision == "bf16" else nullcontext()
            )
            with torch.set_grad_enabled(train), inference_cast:
                for images in batches(trial == 0):
                    if model is not None:
                        target = labels[count:count + len(images)]
                        if train:
                            optimizer.zero_grad(set_to_none=True)
                            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
                                loss = torch.nn.functional.cross_entropy(model(images), target)
                            loss.backward()
                            optimizer.step()
                        else:
                            correct += (model(images).argmax(1) == target).sum()
                    count += len(images)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if count != len(paths):
                raise ValueError(f"processed {count} of {len(paths)} images")
            if trial:
                rates.append(count / elapsed)
    result = dict(
        pipeline=args.pipeline, mode=args.mode, gpu=torch.cuda.get_device_name(),
        images=count, batch_size=args.batch_size, images_per_second=rates,
        median=statistics.median(rates),
    )
    if args.pipeline != "fastlens":
        result["threads"] = args.threads
        result["hw_decoder_load"] = args.hw_decoder_load
    if model is not None:
        result["model"] = str(weights)
        result["precision"] = precision
        if train:
            result["last_loss"] = loss.item()
            if not math.isfinite(result["last_loss"]):
                raise RuntimeError("non-finite fine-tuning loss")
        else:
            result["top1"] = correct.item() / count
    print(json.dumps(result))


if __name__ == "__main__":
    main()
