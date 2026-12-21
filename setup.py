"""Fetch the pinned upstream checkpoint and build the CUDA graph locally."""
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
URL = 'https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th'
SOURCE = '8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4'
TARGET = '6cd4ae29c22a8be0fcddfbe43dc3fa0e394a1529f18f52c3386c8b7b955b05fb'


def verify(path, expected):
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != expected:
            raise SystemExit(f'Unexpected SHA-256 for {path.name}; refusing to proceed.')


def main():
    output = MODELS / 'downfft.onnx'
    if output.exists():
        verify(output, TARGET)
        print('Already verified:', output)
        return
    print('Research use only. Check upstream terms in NOTICE.md before use.')
    if not (MODELS / 'graph.gz').is_file():
        raise SystemExit('Graph template withheld pending licensing review. See models/README.md. No download attempted.')
    verify(MODELS / 'graph.gz', '2405fafb6fe3b16c81ca2c79dc56f1c5dc67fd6fee98687c40ccf0ad90124e4a')
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        work = Path(tmp)
        print('Fetching', URL)
        with urllib.request.urlopen(URL, timeout=90) as response:
            if not response.geturl().startswith('https://'):
                raise SystemExit('Unexpected redirect')
            (work / 'stock.th').write_bytes(response.read(84141912))
        verify(work / 'stock.th', SOURCE)
        with gzip.open(MODELS / 'graph.gz') as src:
            (work / 'blank').write_bytes(src.read(84931124))
        verify(work / 'blank', '8a0b6c305b2ca4b63555422309736ce70b0b4b6ad7d00986a9d4868c321862ef')
        exe = work / 'assemble.exe'
        env = dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp)
        subprocess.run(['rustc', '+stable-x86_64-pc-windows-msvc', '--edition=2021', '-O',
                        'tools/assemble.rs', '-o', exe], cwd=ROOT, check=True, env=env)
        subprocess.run([exe, work], check=True, cwd=ROOT, env=env)
        verify(work / 'ready', TARGET)
        (work / 'ready').rename(output)
    print('Verified:', output, TARGET)


if __name__ == '__main__':
    main()
