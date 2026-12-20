# NS

Package format and training path for neural shading, aimed at **developers**. The repository is open source. It is **not** a one-click trainer for players.

This version covers the package format, Python training/export, the CPU forward pass, checking, and an optional preview window.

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

## Preview window

```bat
python -m ns --preview
```

Opens a window titled `NS Trainer - pipeline_proxy_cheap_v1 on a shaded sphere: reference | network | residual`. Training of `pipeline_proxy_cheap_v1` runs in the background on the CPU while the window shows three panes of a shaded sphere with a fixed light and view:

- left: reference (ground truth) of `pipeline_proxy_cheap_v1`
- middle: current network output
- right: residual, the absolute difference `|network - reference|` multiplied by the residual amplification

The default display shows the first output (diffuse) as grey; the Setting panel can switch to another single output or to 'rgb', which maps outputs 0, 1 and 2 to R, G and B. The reference and network panes share one display scale.

The Setting panel shows the current loss, the minimum loss and the step where it occurred, current minus minimum, the step count, the learning rate, the batch, the residual amplification, the mean squared error over the sphere, and a loss curve. Batch, learning rate, residual amplification and display can be changed and applied while training; Pause and Restart are available.

`--batch` (default 64) is the number of training samples per step, in the command line and in the preview. Training is pure Python on the CPU and does not use video memory, so the batch controls samples per step and does not limit GPU memory. Values below 1 or above 65536 stop with a clear error and exit code 2.

Preview options: `--preview-steps N` stops training after N steps (default: keep training until the window closes), `--preview-size` sets the sphere image size (default 96), `--preview-refresh` sets how many steps pass between pane updates (default 25), `--residual-scale` sets the initial residual amplification (default 10), `--preview-exit-after SECONDS` closes the window after a delay, `--preview-save FILE.ppm` saves the three panes when the window closes, and `--out-dir` writes the trained package when the window closes. The preview uses tkinter from the Python standard library.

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
