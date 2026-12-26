<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Visualization programs

See [all the Python programs](python-tools.md).

## display_particles

Shows particle files in 3D, and can save images.

```bash
python -m cip_python.visualization.display_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input particle files to render |  |
| `-s` | Input spacing |  |
| `--feature` | Feature type for each particle point. Options are: valley\_line (or vessel), ridge\_line (or airway), ridge\_surface (or fissure) and valley\_surface | `vessel` |
| `--irad` | Interparticle distance | `1.2` |
| `--hth` | Threshold on particle strength |  |
| `--maxrad` | Maximum radius to display | `6.0` |
| `--minrad` | Minimum radius to display | `0.5` |
| `--color` | RGB color |  |
| `--opacity` | Opacity values |  |
| `--lut` | Look up table file list for each particle file (comma separated values with R,G,B,Alpha values) |  |
| `-l` | Lung mesh |  |
| `--useFieldData` (flag) | Enable if particle features are stored in Field data instead of Point Data |  |
| `--glyphScale` | Scaling factor for glyph | `1` |
| `--colorBy` | Array name to color by |  |
| `--smooth` (flag) | Enable glpyer smoothing to have a smoother transition between particles |  |
| `--ras` (flag) | Set output for RAS |  |
| `--glyphOutput` | Output vtk with glpyh poly data |  |
| `--capturePrefix` | Prefix filename to save screenshots. This options enables screen capture. Press the "s" key to capture a screenshot. |  |
| `--radius_name` | Array name with the radius information (optional). If this is not provided the radius will be computed from the scale information. |  |
| `--no-display` (flag) | No display mode. Objects will be created but not render. It can be used for off-line saving of glyh vtk file |  |

Source: [cip_python/visualization/display_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/visualization/display_particles.py)

## display_particles_volume

Shows particle files together with the lungs in 3D.

```bash
python -m cip_python.visualization.display_particles_volume --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | TODO |  |
| `-s` | TODO |  |
| `--feature` | TODO | `vessel` |
| `--irad` | interparticle distance | `1.2` |
| `--hth` | TODO | `0` |
| `--color` | TODO |  |
| `--opacity` | TODO |  |
| `-l` | Lungs NRRDs or NHDRs |  |
| `--useFieldData` (flag) | TODO |  |
| `--glpyhScale` | TODO | `1` |
| `--capturePrefix` | Prefix filename to save screenshots. This options enables screen capture. Press the "s" key to capture a screenshot. |  |

Source: [cip_python/visualization/display_particles_volume.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/visualization/display_particles_volume.py)
