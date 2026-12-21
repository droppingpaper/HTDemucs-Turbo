# Third-party notices and publication checklist

**Release hold:** In [Demucs issue 327](https://github.com/facebookresearch/demucs/issues/327), Alexandre Défossez explicitly excludes the weights from the software license and describes scientific use only. The [StemSplit export card](https://huggingface.co/StemSplitio/htdemucs-onnx) does not establish a separate grant from Meta. This checkout excludes the graph template, checkpoint and generated model. Verify rights for the modified graph and any intended weight use separately before changing that policy.

- Original Rust code and documentation: MIT, see LICENSE. This grant does not cover model weights, third-party papers, audio or external runtimes.
- Demucs: Meta Platforms, Inc. and affiliates. [Upstream software notice](licenses/Demucs-MIT.txt) retained. See [research credits](docs/RESEARCH.md). No third-party PDFs are bundled.
- `ort` and `ort-sys`: MIT OR Apache-2.0. `hound`: Apache-2.0. Cargo.lock pins the dependency graph; inspect `cargo metadata --locked --format-version 1` for package licenses. No vendored crates or executable distributions are included.
- ONNX Runtime, CUDA, cuFFT, cuDNN and TensorRT are separate native dependencies. Obtain them from their publishers and review applicable redistribution terms before shipping binaries. FFmpeg is optional and not included.
- In [Demucs issue 508](https://github.com/facebookresearch/demucs/issues/508), Alexandre Défossez described the pretrained weights as provided for research. Treat the local setup workflow as research use only. No permission for commercial use or redistribution of the checkpoint or derived weights is asserted. Seek separate clearance before either.
- Keep weights, recordings, generated stems, secrets, local configurations and runtime binaries out of public history. Check `git ls-files` before publishing. Do not force-add ignored binaries. Use audio you have rights to process.
- See [model provenance and unresolved permissions](models/README.md) before making any model release. A code license is not clearance for the model.
