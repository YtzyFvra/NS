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

## Fields a runtime must validate

Before evaluating a package, a runtime (and the checker `python -m ns.check`) must validate the
manifest and the weights file. A package that fails any check below must be rejected; the
runtime must not fall back to defaults or guess missing values.

### Required fields

These fields must be present. A missing field is an error, and the error lists every missing field.

| Field | Validation rule |
|------|------|
| `format_version` | Integer. Must be a supported version; currently only `1`. Any other value is rejected as unsupported. |
| `kind` | Must be the string `"ns"`. |
| `layer_sizes` | List of at least two positive integers: encoded input size, hidden sizes, output size. |
| `weight_layout` | Must be `"row_major"`. |
| `dtype` | Must be `"float32"` (little-endian IEEE 754 binary32). |
| `inputs` | Non-empty list. Each entry is an object with a non-empty string `name` and `range` = `[min, max]` with `min <= max`. The list order is the order of raw inputs and of `test_vectors[].input`. |
| `outputs` | Non-empty list. Each entry is an object with a non-empty string `name`. The number of entries must equal `layer_sizes[-1]`. |
| `encoding` | Object. `type` must be `"frequency"`; `num_frequencies` must be a positive integer. `raw_dim`, if present, must equal the length of `inputs`. The encoded dimension is `len(inputs) * 2 * num_frequencies`; `encoded_dim`, if present, and `layer_sizes[0]` must equal it. |
| `activation` | Must be `"relu"` (applied after every layer except the last). |
| `output_postprocess` | Object whose `type` is `"none"`: the network outputs are used as they are. |
| `test_vectors` | Non-empty list. Each entry is an object with `input` (a list of `len(inputs)` finite numbers) and `expected_output` (a list of `layer_sizes[-1]` finite numbers). Optional `atol` / `rtol` must be non-negative numbers. |

### Optional fields

`weights_file` defaults to `weights.bin` and, if present, must be a relative path inside the package
directory (no absolute path, drive letter, or `..`). `test_tolerance`, if present, is an object whose
`atol` and `rtol` are non-negative numbers (defaults `1e-4` and `1e-3`). Other fields such as
`material_class`, `reference_function`, `disclaimer`, `created_utc`, and `tool` are informational.

### Weights length

After the manifest is valid, the runtime must check the weights file length against `layer_sizes`.
With `dtype = float32`, the expected size in bytes is

```
4 * sum over layers i: (layer_sizes[i+1] * layer_sizes[i] + layer_sizes[i+1])
```

For `[30,32,32,32,4]` this is `4 * 3236 = 12944` bytes. A shorter or longer file is rejected as a
weights length mismatch. The weights file must also exist.

### Test vectors

Finally the runtime or checker recomputes every test vector with the CPU forward pass
(frequency encoding, then the row-major MLP) and compares it with `expected_output` using
`abs(got - expected) <= atol + rtol * abs(expected)`.

### Checker exit codes

`python -m ns.check <package_dir>` prints `PASS` / `FAIL` lines and a summary.
It exits with `0` when validation and all test vectors pass, `1` when validation fails or a test
vector does not match, and `2` on an unexpected error. A validation failure is reported as
`FAIL manifest: <reason>`, for example `missing required field(s): dtype`,
`unsupported format_version: 2`, or `weights length mismatch`.

## weights.bin layout

Layers are concatenated in order `0 .. L-2`:

1. `W`: `float32`, row-major, shape `[rows, cols] = [layer_sizes[i+1], layer_sizes[i]]`
2. `b`: `float32`, length `rows`

The checker recomputes `test_vectors` with a plain multiply-add forward pass.

## Relation to NTC

Both packages are data plus a manifest, distinguished by `kind`.
