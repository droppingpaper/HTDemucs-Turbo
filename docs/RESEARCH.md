# Research and attribution

This independent project uses the standard Hybrid Transformer Demucs architecture. It is not an official Meta release. These are references, not bundled papers or licenses for weights.

- [Music Source Separation in the Waveform Domain](https://arxiv.org/abs/1911.13254) — Alexandre Défossez, Nicolas Usunier, Léon Bottou and Francis Bach. The waveform encoder–decoder lineage.
- [Hybrid Spectrogram and Waveform Source Separation](https://arxiv.org/abs/2111.03600) — Alexandre Défossez. Parallel spectral and time-domain processing.
- [Hybrid Transformers for Music Source Separation](https://arxiv.org/abs/2211.08553) — Simon Rouard, Francisco Massa and Alexandre Défossez. Cross-domain attention in HTDemucs.
- [Meta Demucs](https://github.com/facebookresearch/demucs) — original implementation and pretrained model definitions. See the [upstream license](https://github.com/facebookresearch/demucs/blob/main/LICENSE).
- [ONNX Runtime TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) and [CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) — execution providers. [NVIDIA cuFFT](https://docs.nvidia.com/cuda/cufft/) supplies GPU transforms. [ort](https://docs.rs/ort/2.0.0-rc.12/ort/) supplies Rust bindings; [hound](https://docs.rs/hound/3.5.1/hound/) handles WAV I/O.
