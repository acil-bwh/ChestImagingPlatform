# Deep learning

`cip_python.dcnn` has two tools with neural networks, one to segment the lungs and one to make a low dose CT look like a high dose one. Install the extra `dcnn`, which has TensorFlow 2.18 or later with Keras 3. A GPU is not necessary: the tools use one if TensorFlow finds it, and the CPU otherwise.

| Part | State |
| --- | --- |
| Lung segmentation | Maintained |
| Low dose to high dose filter | Maintained |
| Training of the networks, and the example of airway flow | Kept as a reference. It was written for TensorFlow 1 and doesn't run with the current versions |

## Trained networks

The files of the networks are not in the repository. The tools look for them by name in the folder of the variable `CIP_DCNN_MODELS_PATH`, and then in `~/.cache/cip/models`. If one is missing, they try to download it, but the server refuses the downloads today. If you don't have the files, [ask for them](development.md#report-a-problem). A file with a different checksum is not used.

| File | Size | Used for |
| --- | --- | --- |
| `lung_segmentation_axial.hdf5`, `lung_segmentation_coronal.hdf5` | 521 MB each | Lungs, by default |
| `AxialModel_v02_94c9243.h5`, `CoronalModel_v02_94c9243.h5` | 177 MB each | Lungs, networks of 2020. Choose them with `--am` and `--cm` |
| `low_dose_to_high_dose_3d2d.h5` | 5 MB | Low dose to high dose |

## Lung segmentation

```bash
python -m cip_python.dcnn.projects.lung_segmenter.lung_segmenter_dcnn \
    --i case1.nrrd --o case1_lungs.nrrd
```

By default it combines an axial and a coronal network. `--t axial` or `--t coronal` uses only one. Other options:

| Option | Use |
| --- | --- |
| `-thirds` | Divides the lungs into thirds |
| `--n 2` | Faster: predicts one of every two slices, and interpolates the others |
| `--batch_size` | A lower number needs less memory |
| `--device cpu` | Always uses the CPU |

The result is a label map with the left and right lungs and the airways (label 512), which the [phenotype programs](workflows.md#measure-the-parenchyma) accept. The versions before December 2026 ignored the coronal network and gave invalid labels in two borders of the image, so their results are different.

For the segmentation without networks, see [Segment the lungs](workflows.md#segment-the-lungs).

## Low dose to high dose

```bash
python -m cip_python.dcnn.projects.low_to_high_dose_filter.low_to_high_dose_filter_dcnn \
    --i low_dose.nrrd --o high_dose.nrrd
```

## Code to train networks

This code is a reference for new projects. The training itself doesn't run with the current TensorFlow.

> **Warning:** The parameter files of the training programs can run code. Use only files from people you trust.

| Module | What it has |
| --- | --- |
| `dcnn.logic.engine.Engine` | Base class that trains, validates and tests a network |
| `dcnn.logic.network.Network` | Base class of the networks |
| `dcnn.logic.metrics_manager.MetricsManager` | Metrics and losses, such as Dice |
| `dcnn.logic.deep_learning_models_manager.DeepLearningModelsManager` | Finds and downloads the trained networks |
| `dcnn.logic.inference` | Chooses the device, and loads networks saved by old versions of Keras |
| `dcnn.logic.utils.Utils` | Helpers for folders, parameters and logs |
| `dcnn.data.h5_manager.H5Manager` | Reads batches of data from H5 files |
| `dcnn.data.data_processing.DataProcessing` | Normalizes, resamples and transforms images |
| `dcnn.data.data_augmentor.DataAugmentor` | Applies random transforms to the training images |
| `input_output.h5_dataset_store.H5DatasetStore` | Creates H5 files with images, tables, keys and their description |
| `input_output.data_operators` | The random transforms: flip, rotate, shift, shear, skew, noise, elastic and others |

Two examples show how they work together: `dcnn/projects/low_to_high_dose_filter`, and `dcnn/example/dcnn_airway_flow`, which estimates the air flow in the airways. `dcnn/example/av_segmentation_dataset_generator.py` makes a training set to separate arteries and veins.

See the options in [the reference](reference/programs-dcnn.md).
