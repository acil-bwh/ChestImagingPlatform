# Workflows

These are the usual analyses, with the commands of each step. The C++ tools must be in `PATH`, and the variables of [the installation page](installation.md#let-python-find-the-tools) must be set. Each name links to the reference with all the options.

- [Prepare the images](#prepare-the-images)
- [Segment the lungs](#segment-the-lungs)
- [Measure the parenchyma](#measure-the-parenchyma)
- [Classify emphysema subtypes](#classify-emphysema-subtypes)
- [Extract and measure the vessels](#extract-and-measure-the-vessels)
- [Extract and measure the airways](#extract-and-measure-the-airways)
- [Segment the lobes and measure the fissures](#segment-the-lobes-and-measure-the-fissures)
- [Measure the body composition](#measure-the-body-composition)
- [Segment and measure nodules](#segment-and-measure-nodules)
- [Register images and measure deformation](#register-images-and-measure-deformation)
- [Review the results](#review-the-results)
- [Run many cases with nipype](#run-many-cases-with-nipype)

## Prepare the images

Sort a folder with mixed DICOM files into one folder for each series, without changing the original:

```bash
python -m cip_python.utils.dicom_series_sorter -i downloaded -o sorted --copy
```

Convert one series to a NRRD file:

```bash
ConvertDicom --dir sorted/patient1/study1/series1 -o case1.nrrd
```

| Also | With |
| --- | --- |
| Remove the personal data of DICOM files | [anonymize_dicom](reference/programs-utils.md#anonymize_dicom). Check the result before you share it: it can't remove text that is written in the image |
| Read the DICOM tags of many folders | [query_dicom_directories](reference/programs-utils.md#query_dicom_directories), [ReadDicomWriteTags](reference/cpp-utilities.md#readdicomwritetags) |
| Make the voxels isotropic | [isotropic_dicom_converter](reference/programs-utils.md#isotropic_dicom_converter), [interpolate_volume](reference/programs-utils.md#interpolate_volume) |
| Reduce the noise | [GenerateMedianFilteredImage](reference/cpp-processing.md#generatemedianfilteredimage), [GenerateNLMFilteredImage](reference/cpp-processing.md#generatenlmfilteredimage) |
| Combine a dual energy CT | [weighted_average_dual_energy_image](reference/programs-utils.md#weighted_average_dual_energy_image) |
| Crop the image around a structure | [CropLung](reference/cpp-processing.md#croplung), `api.crop_lung` |

## Segment the lungs

```bash
GeneratePartialLungLabelMap --ict case1.nrrd -o case1_partialLungLabelMap.nrrd
```

The label map has the upper, middle and lower thirds of each lung, and an approximate airway tree. If the patient was scanned feet first, add `--ff`. For difficult cases, give a rough mask of the lungs with `--hm`.

This label map is the input of most of the next steps. If the lungs are joined in some slices, separate them with [SplitLeftLungRightLung](reference/cpp-segmentation.md#splitleftlungrightlung), or with [lung_splitter](reference/programs-segmentation.md#lung_splitter), which also makes the thirds.

There is also a [neural network](deep-learning.md#lung-segmentation) for this step, which needs files that are not in the repository.

## Measure the parenchyma

```bash
python -m cip_python.phenotypes.parenchyma_phenotypes \
    --in_ct case1.nrrd --in_lm case1_partialLungLabelMap.nrrd \
    --out_csv case1_parenchyma.csv --cid case1 \
    -r WholeLung,LeftLung,RightLung,UpperThird,MiddleThird,LowerThird
```

The table has the low and high attenuation areas, percentiles, intensity statistics, volume and mass of each region. See the [parenchyma phenotypes](phenotypes.md#parenchyma).

| Also | With |
| --- | --- |
| Compare two scans of the same person, already aligned | [parenchyma_phenotypes_progression](reference/programs-phenotypes.md#parenchyma_phenotypes_progression) |
| Complexity of the emphysema, with the fractal dimension | [fractal_dimension_phenotypes](reference/programs-phenotypes.md#fractal_dimension_phenotypes) |
| Correct the intensity with the air of the trachea | [trachea_noise_estimation](reference/programs-utils.md#trachea_noise_estimation) |
| Regional histograms in C++ | [GenerateParenchymaPhenotypes](reference/cpp-quantification.md#generateparenchymaphenotypes) |

### Gas trapping

[gas_trapping](reference/programs-phenotypes.md#gas_trapping) compares an inspiratory and an expiratory CT. It expects both images and their lung label maps in one folder, already registered with [cip_registration](#deformable), and it needs `ANTSJacobian` from ANTs and `c3d` from Convert3D.

It writes the results for the whole lung and for its upper, middle and lower thirds.

> **Note:** Versions before December 2026 used other labels for these regions, so their results are different. Compute them again to compare cases.

## Classify emphysema subtypes

There are two classifiers. Both compare the histogram around each point of the lung with examples of normal lung and of centrilobular, paraseptal and panlobular emphysema.

The first one takes only the CT and a mask, and has its own training data:

```bash
python -m cip_python.classification.local_histogram_emphysema \
    -i case1.nrrd -m case1_partialLungLabelMap.nrrd -o case1_subtypes.nrrd -t 4
```

The second one, [classify_image_subtypes](reference/programs-classification.md#classify_image_subtypes), also uses the distance to the chest wall and any training file. Compute the distance map first:

```bash
ComputeDistanceMap -l case1_partialLungLabelMap.nrrd -d case1_distance.nrrd
python -m cip_python.classification.classify_image_subtypes \
    --in_ct case1.nrrd --in_lm case1_partialLungLabelMap.nrrd --in_distance case1_distance.nrrd \
    --training_file Resources/SubtypesClassification/subtype_training.h5 \
    --out_label case1_subtypes.nrrd --num_threads 4
```

Then the fraction of each subtype is the phenotype `TypeFrac` of [the parenchyma program](#measure-the-parenchyma), and [emphysema_severity](reference/programs-phenotypes.md#emphysema_severity) combines the fractions in a severity index. To build your own training data, see the [classification programs](reference/programs-classification.md).

## Extract and measure the vessels

This script does all the steps for each region: it crops the lung, finds the possible vessels, and extracts the particles.

```bash
mkdir -p tmp
python Scripts/cip_compute_vessel_particles.py \
    -i case1.nrrd -l case1_partialLungLabelMap.nrrd \
    -o case1 --tmpDir tmp -r LeftLung,RightLung
```

It writes `case1_leftLungVesselParticles.vtk` and `case1_rightLungVesselParticles.vtk`. It can take hours for a full CT. The option `--init` chooses how the vessels are found: `Frangi` (the default), `StrainEnergy`, `Threshold`, or your own mask (`VesselMask`) or probability map (`VesselProbability`).

The option `--resampling` chooses how the slices are interpolated: `Linear` (the default), `Cubic`, `Registration` or `Hybrid`.

Clean the particles, give them their region from the label map, and compute the blood volume by vessel size:

```bash
FilterVesselParticleData -i case1_leftLungVesselParticles.vtk -o case1_leftLungVesselFiltered.vtk
LabelParticlesByChestRegionChestType --ip case1_leftLungVesselFiltered.vtk --op case1_leftLungVesselLabeled.vtk \
    --ilm case1_partialLungLabelMap.nrrd --cipt Vessel
python -m cip_python.phenotypes.vasculature_phenotypes \
    -i case1_leftLungVesselLabeled.vtk --cid case1 -r LeftLung --out_csv case1_vessels.csv
```

The script doesn't write the region of the particles. Without the second command, a table by region is empty.

See the [vessel phenotypes](phenotypes.md#vessels). Other useful tools are [MergeParticleDataSets](reference/cpp-particles.md#mergeparticledatasets) to join both lungs, [ReadParticlesWriteConnectedParticles](reference/cpp-particles.md#readparticleswriteconnectedparticles) to connect the points as a tree, and [GenerateStenciledLabelMapFromParticles](reference/cpp-particles.md#generatestenciledlabelmapfromparticles) to draw them in a label map.

## Extract and measure the airways

1. If you only need the airway tree as voxels, give a point inside the trachea, in RAS coordinates:

    ```bash
    SegmentLungAirways -i case1.nrrd -o case1_airways.nrrd -s 0,-20,150
    ```

    The airways have the value 2 in the result.

2. To measure them, extract the airway particles:

    ```bash
    python Scripts/cip_compute_airway_particles.py \
        -i case1.nrrd -l case1_partialLungLabelMap.nrrd \
        -o case1 --tmpDir tmp -r WholeLung
    ```

3. Remove the noise, and measure the wall at every particle:

    ```bash
    FilterAirwayParticleData -i case1_wholelungAirwayParticles.vtk -o case1_airwayFiltered.vtk -s 10
    ComputeAirwayWallFromParticles --ip case1_airwayFiltered.vtk --ict case1.nrrd -o case1_airwayWalls.vtk
    ```

4. Optionally, label the generations (trachea, main bronchi and so on), with [LabelAirwayParticlesByGeneration](reference/cpp-particles.md#labelairwayparticlesbygeneration) and atlases that are already labeled.

5. Compute the phenotypes, such as the wall area percent and Pi10. To have them by region, first give the particles their region with [LabelParticlesByChestRegionChestType](reference/cpp-particles.md#labelparticlesbychestregionchesttype):

    ```bash
    python -m cip_python.phenotypes.airway_phenotypes \
        --in_pd case1_airwayWalls.vtk --cid case1 --out_csv case1_airways.csv
    ```

If the particles have no wall measurements, the table is empty. See the [airway phenotypes](phenotypes.md#airways).

[bronchiectasis](reference/programs-phenotypes.md#bronchiectasis) compares the size of each airway with its artery, from the vessel and airway particles.

## Segment the lobes and measure the fissures

The nipype workflow does all the steps from the CT: it segments the lungs, extracts the fissure particles, fits shape models of the fissures from the atlas of `Resources/LungLobeAtlasData`, and divides the lungs. It needs the extra `nipype`.

```bash
python -m cip_python.nipype.workflows.lung_lobe_segmentation_workflow \
    --in_ct case1.nrrd --out case1_lobes.nrrd
```

If you already have some results, give them to save time: `--ilm` for the lung label map, `--ifp` for the fissure particles, and `--ilvp`, `--irvp`, `--ilap` and `--irap` for the vessel and airway particles, which also help to place the fissures.

The fissures must be visible, so use a CT with thin slices. The CT and the label map must have the same size and position. If the error says `need equal shapes`, add `--perm`, which accepts small differences. The fissure particles are saved next to the label map of `--ilm`, as `cid_fissureParticles.vtk`.

The steps of the workflow, to run them one by one:

| Step | Tool |
| --- | --- |
| Segment the lungs | [GeneratePartialLungLabelMap](reference/cpp-segmentation.md#generatepartiallunglabelmap) |
| Make the shape models for the case | [GenerateLobeSurfaceModels](reference/cpp-processing.md#generatelobesurfacemodels) |
| Extract the fissure particles | [fissure_particles](reference/programs-particles.md#fissure_particles) |
| Remove noise | [FilterFissureParticleData](reference/cpp-particles.md#filterfissureparticledata) |
| Fit the shape models | [FitLobeSurfaceModelsToParticleData](reference/cpp-particles.md#fitlobesurfacemodelstoparticledata) |
| Classify the particles by fissure | [ClassifyFissureParticles](reference/cpp-particles.md#classifyfissureparticles) |
| Divide the lungs | [SegmentLungLobes](reference/cpp-segmentation.md#segmentlunglobes) |

You can also mark some points on each fissure by hand, and give them to `SegmentLungLobes`:

```bash
SegmentLungLobes --ilm case1_partialLungLabelMap.nrrd -o case1_lobes.nrrd \
    --lof -60,-10,120 --lof -70,20,90 --lof -65,45,60 \
    --rof 60,-10,120 --rof 70,20,90 --rof 65,45,60 \
    --rhf 50,60,95 --rhf 80,40,95 --rhf 70,70,93
```

**Fissure completeness.** [fissure_phenotypes](reference/programs-phenotypes.md#fissure_phenotypes) computes which part of the border between the lobes has a visible fissure, from the lobes and the particles of each fissure.

## Measure the body composition

This step needs a label map with the structures, such as the pectoralis muscles or the subcutaneous fat, drawn by hand or by another program.

```bash
python -m cip_python.phenotypes.body_composition_phenotypes \
    --in_ct case1.nrrd --in_lm case1_bodyComposition.nrrd \
    --cid case1 --out_csv case1_body.csv
```

The program computes areas and densities for every structure in the label map. See the [body composition phenotypes](phenotypes.md#body-composition).

**Label maps of TotalSegmentator.** [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) is a separate project that segments more than one hundred structures. This program measures them:

```bash
python -m cip_python.phenotypes.totalsegmentator_phenotypes --task total \
    --in_ct case1.nrrd --in_lm case1_totalsegmentator.nrrd --cid case1 --out_csv case1_ts.csv
```

The other tasks are `bone_tissue` and `aortic_branches`.

## Segment and measure nodules

Segment a nodule from a point inside it, in LPS coordinates:

```bash
GenerateLesionSegmentation -i case1.nrrd -o case1_nodule.nrrd -f --seeds 60,-10,120 --maximumRadius 20
```

The result is a level set, and the border of the nodule is at -0.5. Add `--partSolid` for part-solid nodules.

[nodule_phenotypes](reference/programs-phenotypes.md#nodule_phenotypes) segments the nodule and computes its phenotypes in one step. The nodule comes from an XML file (`--xml`) or from its coordinates:

```bash
python -m cip_python.phenotypes.nodule_phenotypes \
    --in_ct case1.nrrd --cid case1 --coords 60,-10,120 --type Nodule \
    --max_rad 20 --tmp tmp --out_csv case1_nodule.csv \
    --fos_feat all --ms_feat all --glcm_feat all --glrl_feat all --renyi_dim all --geom_meas all
```

> **Note:** The measurements of the lung around the nodule (`--par_feat`) don't work now, and `--compute_all`, which includes them, stops with an error. Choose the other groups one by one, as above.

## Register images and measure deformation

### Affine

```bash
RegisterCT --fct inspiration.nrrd --mct expiration.nrrd \
    --otx exp_to_insp.tfm --oct expiration_aligned.nrrd
```

[affine_registration](reference/programs-registration.md#affine_registration) has more options in Python: rigid, similarity and affine transforms, several metrics, masks, and a procedure that is adjusted for lungs (`--lungpipeline`). Apply the transforms to other images with [ResampleCT](reference/cpp-processing.md#resamplect), and to label maps with [ResampleLabelMap](reference/cpp-processing.md#resamplelabelmap).

### Deformable

[cip_registration](reference/programs-scripts.md#cip_registration) uses ANTs. The images and their label maps must be in one folder, as `<case>.nhdr` and `<case>_partialLungLabelMap.nhdr`:

```bash
python Scripts/cip_registration.py -f case1_insp -m case1_exp \
    --dataDir data --tmpDir tmp -a -e -l --resampledOut
```

### Strain

From the deformation, compute the strain and its principal directions, the measures of deformation, and their statistics by region. The first step needs the extra `itk`.

| Step | Program |
| --- | --- |
| Strain and its eigenvalues | [compute_strain_and_eigenmaps](reference/programs-registration.md#compute_strain_and_eigenmaps) |
| Images of the Jacobian, ADI and SRI | [biomechanical_metrics](reference/programs-utils.md#biomechanical_metrics) |
| Table with the statistics | [biomechanical_phenotypes](reference/programs-phenotypes.md#biomechanical_phenotypes) |

See the [deformation phenotypes](phenotypes.md#lung-deformation).

## Review the results

These programs write images to check many cases quickly:

| To review | Program |
| --- | --- |
| The CT | [ct_qc](reference/programs-quality-control.md#ct_qc) |
| Lungs, thirds and lobes | [lung_segmentation_qc](reference/programs-quality-control.md#lung_segmentation_qc), [QualityControl](reference/cpp-utilities.md#qualitycontrol) |
| Body composition | [body_composition_qc](reference/programs-quality-control.md#body_composition_qc) |
| Vessels | [vasculature_qc](reference/programs-quality-control.md#vasculature_qc) |
| Airways | [airway_qc](reference/programs-quality-control.md#airway_qc), [bronchial_tree_qc](reference/programs-quality-control.md#bronchial_tree_qc) |
| Mucus plugs and marked points | [mucus_plugs_qc](reference/programs-quality-control.md#mucus_plugs_qc), [xml_points_qc](reference/programs-quality-control.md#xml_points_qc) |
| Registration | [ct_registration_qc](reference/programs-quality-control.md#ct_registration_qc) |

[display_particles](reference/programs-visualization.md#display_particles) shows particles in 3D.

To compare a segmentation with a reference, use [compute_dice_coefficient](reference/programs-utils.md#compute_dice_coefficient) or, for lobes, [EvaluateLungLobeSegmentationResults](reference/cpp-quantification.md#evaluatelunglobesegmentationresults).

## Run many cases with nipype

`cip_python.nipype` has an interface for each C++ tool, for some Teem commands and for some Python phenotypes. With them you can build [nipype](https://nipype.readthedocs.io) workflows that run many cases in parallel and don't repeat finished steps:

```python
import nipype.pipeline.engine as pe
from cip_python.nipype.interfaces import cip

lungs = pe.Node(cip.GeneratePartialLungLabelMap(olm=True), name="lungs")
lungs.iterables = ("ict", ["/data/case1.nrrd", "/data/case2.nrrd"])

workflow = pe.Workflow(name="lungs", base_dir="work")
workflow.add_nodes([lungs])
workflow.run(plugin="MultiProc", plugin_args={"n_procs": 4})
```

The [workflows](reference/programs-nipype.md) that are ready to use compute the lobes, the parenchyma phenotypes, the fissure phenotypes and a mask of the vessels.
