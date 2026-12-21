# HTDemucs Turbo

Split stereo music into **vocals** and **instrumental** WAV files with Rust, TensorRT and cuFFT on Windows x64.

## Performance

On an **NVIDIA GeForce RTX 4060 Ti (8 GB)**, Turbo separated 10 tracks totaling **28 minutes and 47 seconds** in **24.49 seconds** from launch to exit with cached TensorRT engines.

| Measurement | Median time | Throughput |
| --- | ---: | ---: |
| Batch processing, including WAV reads and writes | 20.12 s | **85.83× real time** |
| Full CLI run, including model loading and warm-up | 24.49 s | **70.51× real time** |

Results are medians of [three runs](#verify) using the same stereo 44.1 kHz float32 WAV files. Both measurements exclude input conversion and first-time TensorRT engine compilation. The multipliers compare audio duration with elapsed time, not Turbo with stock HTDemucs.

## Setup

- Install Python 3.11+, Rust via rustup (stable MSVC x64), and Visual Studio C++ Build Tools.
- Install an NVIDIA driver, CUDA 12 (including cuFFT and cuBLAS), cuDNN 9 and TensorRT 10. Add their DLL directories to `PATH`.
- Copy the Windows x64 [ONNX Runtime GPU](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) DLLs into `runtime/`, including the shared, CUDA and TensorRT providers. Tested with ONNX Runtime 1.24.4 on an RTX 4060 Ti.

From the repository root in **Command Prompt**:

```bat
cargo +stable-x86_64-pc-windows-msvc build --release --locked
python setup.py
```

Setup downloads Meta’s checkpoint, builds the [Turbo model](models/README.md) locally and verifies its SHA-256. Python isn't needed for inference.

## Separate music

Use **44.1 kHz stereo float32 WAV** files, up to 10 minutes each. To convert other formats with FFmpeg:

```bat
ffmpeg -n -i song.flac -ar 44100 -ac 2 -c:a pcm_f32le mix.wav
```

Run in Command Prompt with a **new** output directory:

```bat
set "ORT_DYLIB_PATH=%CD%\runtime\onnxruntime.dll"
set "PATH=%CD%\runtime;%PATH%"
target\release\htdemucs-turbo.exe output mix.wav
```

Outputs: `output\001-vocals.wav` and `output\001-instrumental.wav`. Append more input paths to process multiple tracks in one GPU session.

The first run can take several minutes to build TensorRT engines. Clear `target\trt` after changing the GPU, model or runtime.

## What makes it Turbo?

Turbo keeps HTDemucs’s waveform and spectrogram branches and uses the original trained weights. The difference is in the **ONNX graph** and the **Rust engine** that runs it.

### The model

- **Four-phase decoding.** Instead of using transposed convolutions to upsample, the decoder predicts groups of samples with ordinary convolutions, then interleaves them in playback order. This gives TensorRT a familiar operation to optimize.
- **Selective precision.** The transformer uses FP16 where it projects expanded features back down, reducing the data those layers move without switching the entire network to half precision. Results can differ from FP32.

### The engine

- **GPU-native audio processing.** Custom cuFFT operators convert between waveforms and spectra on the GPU. Fixed-size windows let the engine reuse FFT plans and working buffers throughout a track.
- **Reconstruction in GPU memory.** A CUDA ring buffer keeps the overlapping tail of each window, blends it into the next and combines drums, bass and other into the instrumental. The CPU receives finished audio instead of stitching together every prediction.
- **One session for the whole batch.** TensorRT stays loaded between songs. Rust can read the next track and write the previous stems while the GPU separates the current track.

## Verify

With the runtime configured, run the model-free tests first, then the GPU test and three-run benchmark:

```bat
cargo +stable-x86_64-pc-windows-msvc test --release --locked
cargo +stable-x86_64-pc-windows-msvc test --release --locked --test inference -- --ignored --nocapture
python tools\benchmark.py mix.wav
```

[Research credits](docs/RESEARCH.md) · [Code license](LICENSE) · [Model and third-party terms](NOTICE.md)
