# Getting started

This page goes from a CT to a table with emphysema measurements. The first part needs only Python. The second part needs the C++ tools too.

## With Python only

[Install the Python package](installation.md#python-package) in a virtual environment, and run this from the folder of the repository. It uses the small images of `Testing/Data/Input`:

```python
from cip_python import api

ct = "Testing/Data/Input/ct-64.nrrd"
label_map = "Testing/Data/Input/lm-64.nrrd"

table = api.compute_parenchyma_phenotypes(
    ct, label_map, "case1",
    regions=["WholeLung", "LeftLung"],
    names=["LAA950", "Perc15", "HUMean", "Volume", "Mass"])

print(table[["Region", "LAA950", "Perc15", "HUMean", "Volume", "Mass"]])
table.to_csv("case1_parenchyma.csv", index=False)
```

The table has one row for each region:

```text
      Region    LAA950 Perc15      HUMean    Volume        Mass
0  WholeLung   0.19662 -955.0 -873.813605  4.554158  597.246226
1   LeftLung  0.225639 -958.0 -874.302997  2.135091  278.926131
```

`LAA950` is the fraction of the lung below -950 HU, `Volume` is in litres and `Mass` in grams. See all the [phenotypes](phenotypes.md).

The same calculation as a program, for all the phenotypes:

```bash
python -m cip_python.phenotypes.parenchyma_phenotypes \
    --in_ct Testing/Data/Input/ct-64.nrrd --in_lm Testing/Data/Input/lm-64.nrrd \
    --out_csv case1_parenchyma.csv --cid case1 -r WholeLung,LeftLung
```

## From your own CT

You need a label map with the lungs, and the C++ tools make it. [Build them](installation.md), and tell Python where they are:

```bash
export CIP_PATH=$PWD/build/conda-release/bin   # macos-release on a Mac
export TEEM_PATH=$PWD/build/conda-release/_deps/Teem-build/bin
export PATH=$CIP_PATH:$TEEM_PATH:$PATH
```

1. Convert the DICOM folder to a single file:

    ```bash
    ConvertDicom --dir dicom_folder -o case1.nrrd
    ```

2. Segment the lungs. The result is a [label map](concepts.md#label-maps) with the thirds of each lung and an approximate airway tree:

    ```bash
    GeneratePartialLungLabelMap --ict case1.nrrd -o case1_partialLungLabelMap.nrrd
    ```

3. Write an image to check the segmentation:

    ```bash
    python -m cip_python.quality_control.lung_segmentation_qc \
        --in_ct case1.nrrd --in_partial case1_partialLungLabelMap.nrrd \
        --qc_partiallung --output_file case1_qc.png
    ```

4. Compute the phenotypes:

    ```bash
    python -m cip_python.phenotypes.parenchyma_phenotypes \
        --in_ct case1.nrrd --in_lm case1_partialLungLabelMap.nrrd \
        --out_csv case1_parenchyma.csv --cid case1 -r WholeLung,LeftLung,RightLung
    ```

## Next steps

- [Concepts](concepts.md) explains the label maps, the regions and the files.
- [Workflows](workflows.md) has the commands for vessels, airways, lobes, body composition and the rest.
- Every C++ tool and Python program shows its options with `--help`.
