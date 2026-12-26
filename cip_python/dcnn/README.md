# Deep learning tools

| Tool | State |
| --- | --- |
| `projects/lung_segmenter/lung_segmenter_dcnn.py` | Maintained |
| `projects/low_to_high_dose_filter/low_to_high_dose_filter_dcnn.py` | The filter is maintained. Its training is legacy |
| `example/dcnn_airway_flow`, training code of `logic/engine.py` | Legacy |

The legacy code is kept as a reference. It was written for TensorFlow 1 and doesn't run with the versions that CIP needs.

Install the packages with `pip install -e '.[dcnn]'`. A GPU is not necessary: the tools use one if TensorFlow finds it,
and the CPU otherwise. `--device cpu` always uses the CPU.

    python -m cip_python.dcnn.projects.lung_segmenter.lung_segmenter_dcnn --i ct.nrrd --o lungs.nrrd
    python -m cip_python.dcnn.projects.low_to_high_dose_filter.low_to_high_dose_filter_dcnn --i ct.nrrd --o filtered.nrrd

## Trained models

The models are not in the repository. The tools search them, without subfolders, in the folder of the variable
`CIP_DCNN_MODELS_PATH` and in `~/.cache/cip/models`. If a model is missing they try to download it. They stop if its
SHA-256 is not the expected one.

| File | Size | Used for |
| --- | --- | --- |
| `lung_segmentation_axial.hdf5` | 521 MB | Lungs, default |
| `lung_segmentation_coronal.hdf5` | 521 MB | Lungs, default |
| `AxialModel_v02_94c9243.h5` | 177 MB | Lungs, models of 2020. Use them with `--am` and `--cm` |
| `CoronalModel_v02_94c9243.h5` | 177 MB | Lungs, models of 2020 |
| `low_dose_to_high_dose_3d2d.h5` | 5 MB | Low dose to high dose filter |
