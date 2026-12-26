<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Programs of the common package

See [all the Python programs](python-tools.md).

## anatomic_structures_manager

Extracts the slices and images of the structures in an XML file of bounding boxes.

```bash
python -m cip_python.common.anatomic_structures_manager --help
```

| Option | Description | Default |
| --- | --- | --- |
| `operation` | Operation. Values: `generate_qc_images`, `extract_slices`, `generate_all_slices_case`. | required |
| `--case_path` | Case file (full path) | required |
| `--xml_path` | GeometryTopologyData XML file (full path) |  |
| `--output_folder`, `-o` | Output figures folder | required |
| `--chest_regions_planes`, `-crp` | List of tuples that contain chest regions and planes. Ex: DESCENDINGAORTA-SAGITTAL, STERNUM-AXIAL |  |
| `--extra_margin`, `-m` | Margin in each plane |  |

Source: [cip_python/common/anatomic_structures_manager.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/common/anatomic_structures_manager.py)

## example_pythonCLI

Template for a new Python program.

```bash
python -m cip_python.common.example_pythonCLI --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i`, `--input` | Input file name | required |
| `-o`, `--output` | Output file name | required |
| `-v`, `--variance` | Variance to use in the smooth filter | `25.0` |
| `-k`, `--maxKernelWidth` | Maximum size of the kernel filter used in the smooth filter | `32` |

Source: [cip_python/common/example_pythonCLI.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/common/example_pythonCLI.py)
