<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Quality control programs

See [all the Python programs](python-tools.md).

## airway_qc

Draws the airway particles and their measurements.

```bash
python -m cip_python.quality_control.airway_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-v` | VTK airway particle filename |  |
| `-o` | Output prefix name |  |

Source: [cip_python/quality_control/airway_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/airway_qc.py)

## body_composition_qc

Writes slices with the segmentation of the body composition on top.

```bash
python -m cip_python.quality_control.body_composition_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input ct file name. |  |
| `--in_body_composition` | Input lung labelmap file name. If input lung labelmaps will be QCed, |  |
| `--window_width` | intensity window width . (optional) | `90` |
| `--window_level` | intensity window level . (optional) | `-50` |
| `--qc_pecs_subcutaneousfat` (flag) | Set to true if want to QC pecs\_subcutaneousfat images |  |
| `--qc_visceral_fat` (flag) | Set to true if want to QC qc\_visceral\_fat. Not yet functional. |  |
| `--qc_all_slices` (flag) | Set to true if want to QC Every slice that has labels. Otherwise, it is assumed that only 1 slice has labels on it. Not yet functional. |  |
| `--qc_regionstypes` (flag) | Set to true if want to QC all the types and regions in a projection. Not yet functional. |  |
| `--output_file` | QC image output file name. |  |
| `--overlay_opacity` | Opacity of QC overlay (between 0 and 1) | `0.7` |
| `--resolution` | Output image resolution (dpi). (optional) | `600` |

Source: [cip_python/quality_control/body_composition_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/body_composition_qc.py)

## bronchial_tree_qc

Draws the airway tree.

```bash
python -m cip_python.quality_control.bronchial_tree_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-a` | VTK airway particle filename |  |
| `-o` | Output prefix name |  |

Source: [cip_python/quality_control/bronchial_tree_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/bronchial_tree_qc.py)

## ct_qc

Writes a mosaic of slices of a CT.

```bash
python -m cip_python.quality_control.ct_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input ct file name for which QC is desired. |  |
| `--window_width` | intensity window width . (optional) | `1100` |
| `--window_level` | intensity window level . (optional) | `-1024` |
| `--output_file` | QC image output file name. |  |
| `--resolution` | Output image resolution (dpi). (optional) | `600` |

Source: [cip_python/quality_control/ct_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/ct_qc.py)

## ct_registration_qc

Writes a mosaic that compares two registered CT images.

```bash
python -m cip_python.quality_control.ct_registration_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct_fixed` | Input ct file name. |  |
| `--in_ct_moving` | Input moving ct file name. |  |
| `--in_partial` | Input lung labelmap file name. Used as a mask to set the Qc bounding box |  |
| `--num_images_per_region` | Number of images to be output per region requested to QC.Images will be extracted evenly throughout the region. This does not apply to CT QC, where 1 image per axis is output (optional) | `3` |
| `--window_width` | intensity window width . (optional) | `1100` |
| `--window_level` | intensity window level . (optional) | `-1024` |
| `--output_file` | QC image output file name. |  |
| `--overlay_opacity` | Opacity of QC overlay or blend between ct1 and ct2 (between 0 and 1) | `0.5` |
| `--resolution` | Output image resolution (dpi). (optional) | `600` |
| `--axial` (flag) | Set if want to QC CT images in the axial plane |  |
| `--sagittal` (flag) | Set if want to QC CT images in the sagittal plane |  |
| `--coronal` (flag) | Set if want to QC CT images in the coronal plane |  |

Source: [cip_python/quality_control/ct_registration_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/ct_registration_qc.py)

## extract_qc_image_from_region

Writes the central slices of one label of a CT.

```bash
python -m cip_python.quality_control.extract_qc_image_from_region --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ct` | Path to the CT image. |  |
| `--lm` | Path to the segmentation label map. |  |
| `-o` | Path to save the output PNG file. |  |
| `-l` | Label id to used to defined bounding box. Axial, sag, and/or coronal images will be extracted from the mid point of the bounding box. |  |
| `--window_center` | Window center for HU (default: -700). | `-700` |
| `--window_width` | Window width for HU (default: 1000). | `1000` |
| `--extend_bbox` | Number of voxels to extend the bounding box in all directions (default: 0). | `0` |
| `--plane` | Plane to extract the slice from (default: all). Values: `coronal`, `axial`, `sagittal`, `all`. | `all` |

Source: [cip_python/quality_control/extract_qc_image_from_region.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/extract_qc_image_from_region.py)

## lung_segmentation_qc

Writes slices with a lung segmentation on top.

```bash
python -m cip_python.quality_control.lung_segmentation_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input ct file name. |  |
| `--in_partial` | Input lung labelmap file name. If input lung labelmaps will be QCed, |  |
| `--in_lobes` | Input lung lobes file name |  |
| `--num_images_per_region` | Number of images to be output per region requested to QC.Images will be extracted evenly throughout the region. This does not apply to CT QC, where 1 image per axis is output (optional) | `3` |
| `--window_width` | intensity window width . (optional) | `900` |
| `--window_level` | intensity window level . (optional) | `-1024` |
| `--qc_partiallung` (flag) | Set to true if want to QC partial lung labelmap images |  |
| `--qc_lunglobes` (flag) | Set to true if want to QC lung lobe images |  |
| `--qc_regionstypes` (flag) | Set to true if want to QC all the types and regions in a projection |  |
| `--output_file` | QC image output file name. |  |
| `--overlay_opacity` | Opacity of QC overlay (between 0 and 1) | `0.85` |
| `--resolution` | Output image resolution (dpi). (optional) | `600` |

Source: [cip_python/quality_control/lung_segmentation_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/lung_segmentation_qc.py)

## mucus_plugs_qc

Writes images to review mucus plugs, from a label map or an XML file of points.

```bash
python -m cip_python.quality_control.mucus_plugs_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input ct file name | required |
| `--in_lm` | Input mucus plugs labelmap file name |  |
| `--in_xml` | Input xml points file name |  |
| `--x_extent` | x extent of each ROI in which the features will be computed. (optional) | `64` |
| `--y_extent` | y extent of each ROI in which the features will be computed. (optional) | `64` |
| `--z_extent` | z extent of each ROI in which the features will be computed. (optional) | `64` |
| `--output_prefix` | Prefix used for output QC images | required |

Source: [cip_python/quality_control/mucus_plugs_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/mucus_plugs_qc.py)

## vasculature_qc

Draws the vessel particles by size.

```bash
python -m cip_python.quality_control.vasculature_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-v` | VTK vessel particle filename |  |
| `-o` | Output prefix name |  |
| `--chest_type_array` | Name of the point data array with the chest region/type values. Use ChestRegionChestType\_nnUNet for nnUNet labels. (default: %default) | `ChestRegionChestType` |

Source: [cip_python/quality_control/vasculature_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/vasculature_qc.py)

## xml_points_qc

Writes an image around each point of an XML file.

```bash
python -m cip_python.quality_control.xml_points_qc --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input ct file name |  |
| `--in_lm` | Input lung labelmap file name |  |
| `--in_xml` | Input xml points file name |  |
| `--x_extent` | x extent of each ROI in which the features will be computed. (optional) | `31` |
| `--y_extent` | y extent of each ROI in which the features will be computed. (optional) | `31` |
| `--z_extent` | z extent of each ROI in which the features will be computed. (optional) | `1` |
| `--output_prefix` | Prefix used for output QC images |  |

Source: [cip_python/quality_control/xml_points_qc.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/quality_control/xml_points_qc.py)
