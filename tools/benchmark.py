"""Time three fresh CLI processes on the same ordered float WAV inputs."""
import hashlib
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
import struct


def frames(path):
    with path.open('rb') as f:
        header = f.read(12)
        if header[:4] != b'RIFF' or header[8:] != b'WAVE':
            raise ValueError(path)
        while True:
            tag, size = struct.unpack('<4sI', f.read(8))
            if tag == b'data':
                if size % 8 or f.tell() + size > path.stat().st_size:
                    raise ValueError(path)
                return size // 8
            f.seek(size + size % 2, 1)


def main():
    inputs = list(map(Path, sys.argv[1:]))
    if not inputs:
        sys.exit('Usage: python tools/benchmark.py song.wav [more.wav ...]')
    lengths = list(map(frames, inputs))
    audio = sum(lengths) / 44100
    print(f'Audio {audio:.6f}s', flush=True)
    baseline = None
    batch, wall = [], []
    for _ in range(3):
        with tempfile.TemporaryDirectory(dir='target') as tmp:
            out = Path(tmp) / 'stems'
            start = time.perf_counter()
            result = subprocess.run([Path('target/release/htdemucs-turbo.exe').resolve(strict=True), out, *inputs], stdout=subprocess.PIPE, encoding='utf-8', check=True)
            wall.append(time.perf_counter() - start)
            print(result.stdout, 'wall', wall[-1], flush=True)
            match = re.search(r'batch including WAV I/O ([0-9.]+)(ms|s|µs)', result.stdout)
            if not match:
                raise RuntimeError('Unexpected CLI timing format')
            batch.append(float(match[1]) * {'s': 1, 'ms': .001, 'µs': .000001}[match[2]])
            hashes = []
            for i, n in enumerate(lengths, 1):
                for stem in ('vocals', 'instrumental'):
                    path = out / f'{i:03}-{stem}.wav'
                    if frames(path) != n:
                        raise RuntimeError(f'Length mismatch: {path}')
                    with path.open('rb') as f:
                        hashes.append(hashlib.file_digest(f, 'sha256').digest())
            if baseline is not None and hashes != baseline:
                raise RuntimeError('Output hashes changed between runs')
            baseline = hashes
    print(len(baseline), 'outputs identical across runs')
    for name, times in [('batch', batch), ('wall', wall)]:
        median = statistics.median(times)
        print(f'{name} median {median:.4f}s, {audio / median:.2f}x')


if __name__ == '__main__':
    main()
