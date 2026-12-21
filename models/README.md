# Turbo CUDA model

Run `python setup.py` from the repository root after reviewing [NOTICE.md](../NOTICE.md). Setup retrieves [Meta’s standard HTDemucs checkpoint](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th) and checks the SHA-256 pinned in [setup.py](../setup.py). A matching existing model is reused; a mismatch stops setup.

`graph.gz` is the compressed graph template with learned tensor slots zeroed. [The Rust assembler](../tools/assemble.rs) reads fixed byte ranges without unpickling the checkpoint. `layout.tsv` maps 549 slots by destination offset, source offset, element count, ONNX type, transformation, rows and columns. Transformations include copying, transposing, four-phase rearrangement and repeating decoder biases. This is a recipe for one exact checkpoint, not a general exporter.

The finished `models/downfft.onnx` must match [SHA256SUMS](SHA256SUMS). The graph accepts float32 stereo `[1,2,343980]` at 44.1 kHz and predicts `[1,4,2,343980]` in drums, bass, other, vocals order. It requires Turbo’s custom CUDA FFT operators. The CLI exports vocals and summed accompaniment.

Hashes establish file identity, not permission to redistribute or musical accuracy. Bleed and boundary artifacts remain possible. Keep generated weights and TensorRT caches local.

## Provenance and publication limits

The Turbo graph derives from the [StemSplitio HTDemucs ONNX export](https://huggingface.co/StemSplitio/htdemucs-onnx/tree/d54ed9eb60e258ea82131c6ee14578628816456a). Its model card lists MIT. The stock development file `htdemucs.onnx` matches the upstream LFS SHA-256 `68d0bf16428ef66e692cdff8a9ccf28f1ef3f69440d57e58605a4cc55fcc5e74`. This verifies the stock file, not the complete chain of transformations into the template. Changes include the phase decoder, selective precision and custom FFT nodes. The template retains graph structure and signal-processing constants even though learned slots are blank.

Before publishing the template, verify the precise source artifact and applicable attribution notice. Do not interpret the export’s license label as clearance for Meta’s pretrained weights. See [third-party notices](../NOTICE.md) and [upstream discussion](https://github.com/facebookresearch/demucs/issues/508). The downloader changes where the weights come from, not what rights users have.
