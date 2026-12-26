<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Programs of the Python interface

See [all the Python programs](python-tools.md).

## crop_lung

Crops a CT and its label map, with the same options as the C++ tool `CropLung`.

```bash
python -m cip_python.api.crop_lung --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ict` | Input CT image | required |
| `--ilm` | Input label map | required |
| `--oct` | Output CT image |  |
| `--olm` | Output label map |  |
| `--cipr`, `--regions` | Regions to crop, separated by commas |  |
| `--cipt`, `--types` | Types to crop, separated by commas |  |
| `--rpair` | Regions of the region-type pairs to crop |  |
| `-w`, `--tpair` | Types of the region-type pairs to crop |  |
| `-p`, `--padding` | Voxels to add in x,y,z | `0,0,0` |
| `-m`, `--maskFlag` | Change the voxels of the CT that are 0 in the label map. Values: `0`, `1`. | `1` |
| `-v`, `--value` | Value for those voxels | `0` |

Source: [cip_python/api/crop_lung.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/api/crop_lung.py)
