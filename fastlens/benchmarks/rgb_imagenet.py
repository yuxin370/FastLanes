"""Compare normalized RGB delivery, pretrained inference and fine-tuning on the same JPEGs."""

import argparse
import csv
import json
import math
import os
import statistics
import time
from contextlib import ExitStack, nullcontext
from itertools import islice
from pathlib import Path

import torch
from torchvision import models

from fastlens.benchmarks.baselines.system_rgbnomore.inference import model_factory
from fastlens.profiles.rgb import IMAGENET_224, IMAGENET_224_BICUBIC, RGBNOMORE_224, RGBNOMORE_256
from fastlens.torch import DirectDctPipeline


PROFILES = {
    "vit_b_16": IMAGENET_224,
    "mobilenet_v2": IMAGENET_224,
    "mobilenet_v2_dctnet": IMAGENET_224,
    "resnet50": IMAGENET_224,
    "efficientnet_b0": IMAGENET_224_BICUBIC,
    "vitti": RGBNOMORE_224,
    "swinv2_t": RGBNOMORE_256,
}
RGBNOMORE_MODELS = {"vitti": model_factory.VITTI_MODEL_ID, "swinv2_t": model_factory.SWINV2_T_MODEL_ID}


def dali_reader(paths, batch_size, threads, roi, hw_decoder_load, profile):
    from nvidia.dali import fn, pipeline_def, types

    crop = 256 if profile == RGBNOMORE_256 else 224
    interpolation = types.INTERP_CUBIC if profile == IMAGENET_224_BICUBIC else types.INTERP_LINEAR
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if profile in (RGBNOMORE_224, RGBNOMORE_256):
        mean = std = (0.5, 0.5, 0.5)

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
            interp_type=interpolation, antialias=True,
        )
        return fn.crop_mirror_normalize(
            pixels, device="gpu", dtype=types.FLOAT, output_layout="CHW", crop=(crop, crop),
            mean=[255 * x for x in mean], std=[255 * x for x in std],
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


def fastlens_reader(stack, manifest, size, batch_size, profile):
    pipe = stack.enter_context(DirectDctPipeline(manifest, profile=profile, batch_size=batch_size))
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


def labels_for(paths, index_csv=None):
    if index_csv is None:
        # torchvision classifiers use lexicographic WNID order.
        root = Path(paths[0]).parent.parent
        classes = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("n"))
        indices = {name: i for i, name in enumerate(classes)}
    else:
        # Both RGB-no-more checkpoints use the original numeric ILSVRC labels.
        with index_csv.open() as f:
            indices = {Path(r["Filepath"]).parent.name: int(r["Label"]) for r in csv.DictReader(f)}
    if len(indices) != 1000 or set(indices.values()) != set(range(1000)):
        raise ValueError("expected a complete ImageNet-1K WNID to class mapping")
    return torch.tensor([indices[Path(p).parent.name] for p in paths])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--paths", type=Path, help="JPEG paths in manifest image-ID order")
    parser.add_argument("--pipeline", choices=["fastlens", "dali", "dali-roi"], default="fastlens")
    parser.add_argument("--mode", choices=["input", "inference", "finetune"], default="inference")
    parser.add_argument("--model", choices=PROFILES, default="vit_b_16")
    parser.add_argument("--rgbnomore-root", type=Path, default=Path.home() / "RGB-no-more")
    parser.add_argument("--rgbnomore-data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/system_rgbnomore/e2e_v2",
                        help="directory containing indexbase_val.csv and checkpoints/ for vitti and swinv2_t")
    parser.add_argument("--precision", choices=["fp32", "bf16"], help="default FP32 inference, BF16 fine-tuning")
    parser.add_argument("--images", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8, help="DALI CPU threads")
    parser.add_argument("--hw-decoder-load", type=float, default=0.65, help="DALI hardware JPEG decoder fraction")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    profile = PROFILES[args.model]
    if profile == RGBNOMORE_256 and args.pipeline == "dali-roi":
        parser.error("SwinV2-T uses the entire 512x512 source, use --pipeline dali")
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
        if args.model in RGBNOMORE_MODELS:
            spec = model_factory.resolve_model(RGBNOMORE_MODELS[args.model])
            weights = spec.rgb_checkpoint_name
            labels = labels_for(paths, args.rgbnomore_data / "indexbase_val.csv").cuda()
            model = model_factory.build_rgb_model(
                args.rgbnomore_root, args.rgbnomore_data / "checkpoints" / weights,
                torch.device("cpu"), model_id=spec.model_id,
            )
        elif args.model == "mobilenet_v2_dctnet":
            if os.environ.get("DCTNET_PROFILE") not in ("mobilenet24", "mobilenet32"):
                parser.error("set DCTNET_PROFILE=mobilenet24 or mobilenet32 for the DCTNet RGB adapter")
            from fastlens.benchmarks.dct_models import rgb as dctnet_rgb

            labels = labels_for(paths).cuda()
            weights = dctnet_rgb.CHECKPOINT.name
            model = dctnet_rgb.model().requires_grad_(train)
        else:
            labels = labels_for(paths).cuda()
            weights = models.get_model_weights(args.model).IMAGENET1K_V1
            model = models.get_model(args.model, weights=weights)
        if train:
            # Keep the CPU weights and buffers for restoring each independent trial.
            state = model.state_dict()
        model.cuda().train(train)

    with ExitStack() as stack:
        if args.pipeline == "fastlens":
            batches = fastlens_reader(stack, args.manifest, len(paths), args.batch_size, profile)
        else:
            batches = dali_reader(
                paths, args.batch_size, args.threads, args.pipeline == "dali-roi", args.hw_decoder_load, profile
            )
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
        pipeline=args.pipeline, mode=args.mode, profile=profile.id, gpu=torch.cuda.get_device_name(),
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
