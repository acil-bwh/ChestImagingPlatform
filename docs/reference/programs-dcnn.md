<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Deep learning programs

See [all the Python programs](python-tools.md).

## av_segmentation_dataset_generator

Example that creates a training dataset for artery and vein segmentation.

```bash
python -m cip_python.dcnn.example.av_segmentation_dataset_generator --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ict` | Input CT (.nrrd) |  |
| `--ilm` | Input partial lung label map file (.nrrd) |  |
| `--ist` | Input stenciled AV file (.nrrd) |  |
| `--nbp` | Number of 64x64x64 patches to extract from original image |  |
| `--cid` | Input case ID of the CT |  |
| `--sid` | Input subject ID of the CT | required |
| `--o` | Output filename (.h5) | required |

Source: [cip_python/dcnn/example/av_segmentation_dataset_generator.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/dcnn/example/av_segmentation_dataset_generator.py)

## airway_flow_run_training_testing

Example that trains and tests a network for airway flow.

> **Note:** It is kept as a reference: the training doesn't run with the current TensorFlow. See [deep learning](../deep-learning.md).

```bash
python -m cip_python.dcnn.example.dcnn_airway_flow.airway_flow_run_training_testing --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--operation` | Operations allowed: \[TRAIN\|TEST\|CV\] | required |
| `--train_dataset` | Input train dataset (.csv) |  |
| `--output_folder` | Folder to save algorithm outputs. Required for both TRAIN and TEST operations |  |
| `--network_description` | Network description. Required for both TRAIN and TEST operations. Format should be: v\<version\_number\>\_#\<GitHubTag\> |  |
| `--test_dataset` | .csv file with the dataset for testing. Required for both TRAIN and TEST operations |  |
| `--test_dataset_dauA` | .csv file with the dataset for testing double bifurcation. If not specified, only the test\_dataset will be used for testing |  |
| `--test_dataset_dauB` | .csv file with the dataset for testing double bifurcation. If not specified, only the test\_dataset will be used for testing |  |
| `-save_arch` (flag) | Flag to save the network architecture |  |

Source: [cip_python/dcnn/example/dcnn_airway_flow/airway_flow_run_training_testing.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/dcnn/example/dcnn_airway_flow/airway_flow_run_training_testing.py)

## engine

Template of the training engine, which other projects extend.

> **Note:** It is kept as a reference: the training doesn't run with the current TensorFlow. See [deep learning](../deep-learning.md).

```bash
python -m cip_python.dcnn.logic.engine --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--operation` | TRAIN / TEST, etc. Values: `TRAIN`, `TEST`. | required |
| `--params_file` | Parameters file | required |
| `--output_folder` | Program output logging folder (additional) |  |

Source: [cip_python/dcnn/logic/engine.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/dcnn/logic/engine.py)

## low_to_high_dose_engine

Trains and tests the low-dose to high-dose networks.

> **Note:** It is kept as a reference: the training doesn't run with the current TensorFlow. See [deep learning](../deep-learning.md).

```bash
python -m cip_python.dcnn.projects.low_to_high_dose_filter.low_to_high_dose_engine --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--operation` | TRAIN / TEST, etc. Values: `TRAIN`, `TEST`. | required |
| `--output_folder` | Program output logging folder (additional) | required |
| `--params_file` | Parameters file. Required for both TRAIN/TEST operations. | required |

Source: [cip_python/dcnn/projects/low_to_high_dose_filter/low_to_high_dose_engine.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/dcnn/projects/low_to_high_dose_filter/low_to_high_dose_engine.py)

## low_to_high_dose_filter_dcnn

Makes a low-dose CT look like a high-dose one with a neural network.

> **Note:** It needs the file of the network. See [deep learning](../deep-learning.md).

```bash
python -m cip_python.dcnn.projects.low_to_high_dose_filter.low_to_high_dose_filter_dcnn --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--i` | Input low dose file (.nrrd) | required |
| `--m` | Optional CNN model path (.h5) for low dose to high dose image filtering. |  |
| `--o` | Output file (.nrrd) | required |
| `--device` | Device that runs the network. By default, a GPU if there is one and the CPU otherwise. Values: `auto`, `cpu`, `gpu`. | `auto` |

Source: [cip_python/dcnn/projects/low_to_high_dose_filter/low_to_high_dose_filter_dcnn.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/dcnn/projects/low_to_high_dose_filter/low_to_high_dose_filter_dcnn.py)

## lung_segmenter_dcnn

Segments the lungs with neural networks.

> **Note:** It needs the files of the networks. See [deep learning](../deep-learning.md).

```bash
python -m cip_python.dcnn.projects.lung_segmenter.lung_segmenter_dcnn --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--i` | Input CT file (.nrrd) | required |
| `--t` | Options: \[axial\|coronal\|combined\]. Values: `axial`, `coronal`, `combined`. | `combined` |
| `--am` | Optional. CNN model for axial lung segmentation (.h5). If not specified the default model will be used. |  |
| `--cm` | Optional. CNN model for coronal lung segmentation (.h5). If not specified the default model will be used. |  |
| `--n` | Predict one of every N slices and interpolate the rest | `1` |
| `--o` | Output labelmap file (.nrrd) | required |
| `-thirds` (flag) | Flag to split lung segmentation into thirds |  |
| `--device` | Device that runs the networks. By default, a GPU if there is one and the CPU otherwise. Values: `auto`, `cpu`, `gpu`. | `auto` |
| `--batch_size` | Number of slices predicted at the same time. Use a lower number if the memory is not enough | `8` |

Source: [cip_python/dcnn/projects/lung_segmenter/lung_segmenter_dcnn.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/dcnn/projects/lung_segmenter/lung_segmenter_dcnn.py)
