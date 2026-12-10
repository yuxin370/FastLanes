"""Compare existing ResNet checkpoints at layer2 strides 1/2 on an idle H100.

Record RTX 4090 model-only references alongside the stride measurements.
The model change is local to each worker; upstream constructors are unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def worker(args):
    os.environ['DCTNET_PROFILE'] = args.profile
    from fastlens.benchmarks.dct_models import backend

    original = backend.model

    def model(*positional, **keywords):
        net = original(*positional, **keywords)
        block = net.model[1][0]
        block.conv2.stride = (args.stride, args.stride)
        block.downsample[0].stride = (args.stride, args.stride)
        block.stride = args.stride
        return net

    backend.model = model
    if args.worker == 'validation':
        from fastlens.benchmarks.dct_models import evaluate_shards
        sys.argv = [__file__, '--data', str(ROOT / 'fastlens/data/compressed/imagenet512_val_release_v1'),
                    '--count', '50000', '--batch-size', '64', '--input-geometry', 'source512',
                    '--pushdown', 'off', '--crop-execution-mode', 'vector-range-read-selected-decode',
                    '--output-layout', 'projected', '--native-runtime', 'b6', '--physical-prefix',
                    '--baseline-dir', str(args.output / 'unused'), '--output-dir', str(args.output)]
        evaluate_shards.main()
        result = args.output / 'N_50000.json'
    else:
        from fastlens.benchmarks.development.diagnostics import model_only
        result = args.output / 'result.json'
        sys.argv = [__file__, '--model', args.profile, '--domain', 'dct', '--batch-size', '64',
                    '--output', str(result)]
        model_only.main()
    record = json.loads(result.read_text())
    record.update(layer2_stride=args.stride, weights='original checkpoint; no fine-tuning')
    result.write_text(json.dumps(record, indent=2) + '\n')


def run_suite(output):
    from fastlens.benchmarks.execution import inference_load
    from fastlens.benchmarks.system_dct_major.common import parse_manifest

    class TargetGpuGuard(inference_load.ResourceGuard):
        def blockers(self, owned=()):
            blocked = super().blockers(owned)
            # This experiment explicitly permits activity on other GPUs.
            target_pids = {o['pid'] for o in self.observations if o.get('gpu') == self.gpu_uuid}
            return blocked & target_pids

    inference_load.ResourceGuard = TargetGpuGuard
    run = inference_load.run
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'fastlens/data/compressed/imagenet512_val_release_v1/manifest.bin'
    paths = [Path(shard['fls_path']) for shard in parse_manifest(source)['shards']]
    devices = {'H100': 'GPU-d6e80e78-00d8-8e4b-0c81-a403bebe0d76',
               '4090': 'GPU-40c637bd-acf5-ea1a-0df8-617138228467'}
    prefix = ['numactl', '--cpunodebind=0', '--membind=0', sys.executable]
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT}/build/fastlens/torch',
               TMPDIR=str(Path.home() / 'tmp'), PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1')

    def measure(destination, command, environment, input_paths=None):
        # Other users' recurring jobs interrupted this probe. Preserve each
        # attempt and reuse only a finished, uncontended process result.
        attempt = destination
        number = 0
        while True:
            metadata = attempt / 'run.command.json'
            if metadata.exists():
                if json.loads(metadata.read_text()).get('returncode') == 0:
                    return
            else:
                attempt.mkdir(parents=True, exist_ok=True)
                actual = [s.replace(str(destination), str(attempt)) for s in command]
                try:
                    run(actual, attempt, environment, input_paths)
                    return
                except RuntimeError as error:
                    if not str(error).startswith('Target GPU contention:'):
                        raise
                    print(f'INTERRUPTED {attempt}: {error}; waiting before a fresh attempt', flush=True)
                    time.sleep(30)
            number += 1
            attempt = destination / f'attempt_{number}'

    for profile in ('resnet24', 'resnet64'):
        for stride in (1, 2):
            for mode in ('validation', 'model-only'):
                destination = output / 'H100' / profile / f'stride{stride}' / mode
                command = [*prefix, str(Path(__file__).resolve()), '--worker', mode,
                           '--profile', profile, '--stride', str(stride), '--output', str(destination)]
                measure(destination, command, dict(env, CUDA_VISIBLE_DEVICES=devices['H100']),
                    paths if mode == 'validation' else None)
                print(f'COMPLETE H100 {profile} stride={stride} {mode}', flush=True)
    # RGB models are shared by the 24/32 and 24/64 channel variants.
    references = [('efun', 'rgb'), ('efun', 'dct'), ('mobilenet32', 'dct'),
                  ('resnet24', 'rgb'), ('resnet24', 'dct'), ('resnet64', 'dct')]
    for profile, domain in references:
        destination = output / '4090' / profile / f'model_only_{domain}'
        command = [*prefix, str(ROOT / 'fastlens/benchmarks/development/diagnostics/model_only.py'), '--model', profile,
                   '--domain', domain, '--batch-size', '50' if profile == 'swinv2' else '64',
                   '--output', str(destination / 'result.json')]
        measure(destination, command, dict(env, CUDA_VISIBLE_DEVICES=devices['4090']))
        print(f'COMPLETE 4090 {profile} {domain} model-only', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', choices=('validation', 'model-only'))
    parser.add_argument('--profile', choices=('resnet24', 'resnet64'))
    parser.add_argument('--stride', type=int, choices=(1, 2))
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        if args.profile is None or args.stride is None:
            parser.error('worker requires --profile and --stride')
        worker(args)
    else:
        run_suite(args.output)
