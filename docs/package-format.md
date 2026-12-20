# NS package format (format_version = 1)

## Overview

An **NS package** is a directory that contains at least:

- `manifest.json`: the manifest
- `weights.bin`: `float32`, **row-major** weights and biases, stored layer by layer

The `kind` field is fixed to `"ns"`, and shares the same manifest approach as an NTC package (`kind=ntc`).

## Manifest fields

| Field | Meaning |
|------|------|
| `format_version` | `1` |
| `kind` | `"ns"` |
| `material_class` | Material or proxy class, for example `pipeline_proxy_cheap_v1` |
| `layer_sizes` | Layer sizes including the encoded input and the output, for example `[30,32,32,32,4]` |
| `weight_layout` | Must be `row_major` |
| `weights_file` | Default `weights.bin` |
| `dtype` | `float32` |
| `inputs[]` | Name, range, and meaning of each raw input |
| `outputs[]` | Name and meaning of each output |
| `encoding` | Frequency encoding and similar: `num_frequencies`, formula |
| `activation` | Hidden-layer activation; `relu` in the first version |
| `output_postprocess` | For example `{"type":"none"}` |
| `reference_function` | Description of the reference function fitted during training |
| `test_vectors[]` | `input` / `expected_output` / `atol` / `rtol` |
| `test_tolerance` | Default tolerance |
| `disclaimer` | States that the fitted function is a pipeline stand-in, not a claim of runtime speedup |

## weights.bin layout

Layers are concatenated in order `0 .. L-2`:

1. `W`: `float32`, row-major, shape `[rows, cols] = [layer_sizes[i+1], layer_sizes[i]]`
2. `b`: `float32`, length `rows`

The checker recomputes `test_vectors` with a plain multiply-add forward pass.

## Relation to NTC

Both packages are data plus a manifest, distinguished by `kind`.
