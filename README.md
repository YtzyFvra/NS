# NS

Package format and training path for neural shading, aimed at **developers**. The repository is open source. It is **not** a one-click trainer for players.

This version covers the package format, Python training/export, the CPU forward pass, and checking.

The fitted target is the cheap reference function `pipeline_proxy_cheap_v1`. It is a simple reference function used to exercise the pipeline, not a finished material.

## Requirements

- Python 3.10+
- **Standard library only** (no NumPy dependency)

## Package format

See [docs/package-format.md](docs/package-format.md). The manifest uses `kind=ns`. The weights file `weights.bin` is float32 and row-major.

The network geometry follows the small Disney-sample network:

- 5 raw inputs: `N·L, N·V, N·H, L·H, roughness`
- Frequency encoding to 30 dimensions (3 frequencies of sin/cos per input)
- 3 hidden layers, width 32, ReLU
- 4 outputs (proxy terms)

## Train and export

```bat
python -m ns --out-dir .\out-ns-proxy --steps 4000
```

Or:

```bat
python -m ns.train --out-dir .\out-ns-proxy --steps 4000
```

## Check a package (recompute test vectors)

```bat
python -m ns.check .\out-ns-proxy
```

The checker first validates the manifest fields a runtime must check when loading a package (`format_version`, `kind`, `layer_sizes`, `weight_layout`, `dtype`, `inputs`, `outputs`, `encoding`, `activation`, `output_postprocess`, `test_vectors`) and the weights file length, then recomputes the test vectors on the CPU. It fails if a required field is missing, if `format_version` is not supported, or if the weights length does not match `layer_sizes`. Exit code `0` means success, `1` means a validation or test-vector failure. See [docs/package-format.md](docs/package-format.md#fields-a-runtime-must-validate).

## CPU tests

```bat
python -m unittest discover -s tests -v
```

## Relation to NTC-Trainer

NTC-Trainer writes neural texture compression packages (`kind=ntc`). This repository writes shading MLP packages (`kind=ns`). Both use the same manifest approach, distinguished by `kind`.

## License

GPL-3.0 (see `LICENSE`). Do not add NVIDIA RTXNS/RTXNTC SDK source or binaries to this repository.
