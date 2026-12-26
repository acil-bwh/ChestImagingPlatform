<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# HDF5 programs

See [all the Python programs](python-tools.md).

## concat_full_h5s

Joins several complete HDF5 files with the same structure into one.

```bash
python -m cip_python.input_output.concat_full_h5s --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--descr` | Description of the final h5 | required |
| `--paths_list` | .txt file containing the full paths to the single h5 files to merge | required |
| `--override` (flag) | If specified, the existence of a previous h5 file will be ignored and it will be overwritten |  |
| `--o` | Output h5 file | required |

Source: [cip_python/input_output/concat_full_h5s.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/input_output/concat_full_h5s.py)

## concat_h5_datasets

Joins the datasets of several HDF5 files into one file.

```bash
python -m cip_python.input_output.concat_h5_datasets --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--descr` | Description of the final h5 | required |
| `--paths_list` | .txt file containing the full paths to the single h5 files to merge | required |
| `--override` (flag) | If specified, the existence of a previous h5 file will be ignored and it will be overwritten |  |
| `--o` | Output h5 file | required |

Source: [cip_python/input_output/concat_h5_datasets.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/input_output/concat_h5_datasets.py)
