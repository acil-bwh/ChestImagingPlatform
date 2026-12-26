<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Phenotype programs

See [all the Python programs](python-tools.md).

## airway_phenotypes

Computes airway dimensions, wall area and Pi10 from measured airway particles.

```bash
python -m cip_python.phenotypes.airway_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_pd` | Input airway particles |  |
| `--out_csv` | Output csv file in which to store the computed dataframe |  |
| `--cid` | The database case ID |  |
| `-r` | Chest regions. Should be specified as a common-separated list of string values indicating the desired regions over which to compute the phenotypes. E.g. LeftLung,RightLung would be a valid input. |  |
| `-t` | Chest types. Should be specified as a common-separated list of string values indicating the desired types over which to compute the phenotypes. E.g.: Vessel,NormalParenchyma would be a valid input. |  |
| `-p` | Chest region-type pairs. Should be specified as a common-separated list of string values indicating what region-type pairs over which to compute phenotypes. For a given pair, the first entry is interpreted as the chest region, and the second entry is interpreted as the chest type. E.g. LeftLung,Vessel would be a valid entry. Note that region-type pairs are interpreted differently in the case of the TypeFrac phenotype. In that case, the specified pair is used to compute the fraction of the chest type within the chest region. |  |
| `-e` | List of exclusion airway particles that should not be considered for computation. The supported format is a text file with point ids |  |
| `--pi_ll` | Lower limit of the internal airway perimeter to compute Pi-related measurements | `7.5` |
| `--pi_ul` | Upper limit of the internal airway perimeter to compute Pi-related measurments | `25` |
| `--dnn` (flag) | Use dnn measurements |  |

Source: [cip_python/phenotypes/airway_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/airway_phenotypes.py)

## biomechanical_phenotypes

Computes statistics of the deformation of the lungs: Jacobian, ADI and SRI.

```bash
python -m cip_python.phenotypes.biomechanical_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_J` | Input J file |  |
| `--in_ADI` | Input ADI file |  |
| `--in_SRI` | Input SRI file |  |
| `--in_lm` | Input label map containing structures of interest |  |
| `--out_csv` | Output csv file in which to store the computed dataframe |  |
| `--cid` | The database case ID |  |
| `-r` | Chest regions. Should be specified as a common-separated list of string values indicating the desired regions over which to compute the phenotypes. E.g. LeftLung,RightLung would be a valid input. |  |
| `-t` | Chest types. Should be specified as a common-separated list of string values indicating the desired types over which to compute the phenotypes. E.g.: Vessel,NormalParenchyma would be a valid input. |  |
| `-p` | Chest region-type pairs. Should be specified as a common-separated list of string values indicating what region-type pairs over which to compute phenotypes. For a given pair, the first entry is interpreted as the chest region, and the second entry is interpreted as the chest type. E.g. LeftLung,Vessel would be a valid entry. Note that region-type pairs are interpreted differently in the case of the TypeFrac phenotype. In that case, the specified pair is used to compute the fraction of the chest type within the chest region. |  |

Source: [cip_python/phenotypes/biomechanical_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/biomechanical_phenotypes.py)

## body_composition_phenotypes

Computes areas and densities of muscles, fat and other structures.

```bash
python -m cip_python.phenotypes.body_composition_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT file |  |
| `--in_lm` | Input label map containing structures of interest |  |
| `--out_csv` | Output csv file in which to store the computed dataframe |  |
| `--cid` | The case ID |  |
| `--pheno_names` | Comma separated list of phenotype value names to compute. |  |

Source: [cip_python/phenotypes/body_composition_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/body_composition_phenotypes.py)

## bronchiectasis

Compares the size of each airway with its artery, from particles.

```bash
python -m cip_python.phenotypes.bronchiectasis --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-v` | VTK vessel particle filename |  |
| `-a` | VTK airway particle filename |  |
| `-o` | Output prefix name |  |
| `--p` (flag) | Flag to enable plotting |  |
| `--dnn` (flag) | Flag to use dnn measurements |  |
| `--artery` (flag) | Flag to use only particles classified as artery |  |
| `--ratio_to_particles` (flag) | Flag to add AV ratio to airway particle file |  |

Source: [cip_python/phenotypes/bronchiectasis.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/bronchiectasis.py)

## diaphragm_thickness

Measures the thickness of the diaphragm from particles.

```bash
python -m cip_python.phenotypes.diaphragm_thickness --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | VTK diaphragm particle filename |  |
| `-o` | Output prefix name |  |
| `-s` | Image spacing | `0.625` |
| `-p` (flag) | Enable plotting |  |

Source: [cip_python/phenotypes/diaphragm_thickness.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/diaphragm_thickness.py)

## emphysema_severity

Computes the emphysema severity index from the fractions of the emphysema subtypes.

```bash
python -m cip_python.phenotypes.emphysema_severity --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input features file with the existing features consisting on 6 emphysema subtypes (N, LH\_PS, LH\_PL, LH\_CL1, LH\_CL2, LH\_CL3). | `Resources/EmphysemaSeverity/Testing_emphysemaClassificationPhenotypes.csv` |
| `-o` | Output csv file with the severity values |  |
| `--interp_method` | Interpolation method using for the patient-specific path. Only spline defined so far. Values: `linear`, `spline`, `nearest`. | `spline` |
| `--single_path` (flag) | Set to True for using 1 severity path instead of multiple (4) paths |  |
| `--col_idx` | column indexes (0-based and comman separated) for the LH quantities | `1,6` |
| `--training` | Training features file with the existing features consisting on 6 emphysema subtypes (N, LH\_PS, LH\_PL, LH\_CL1, LH\_CL2, LH\_CL3) . | `Resources/EmphysemaSeverity/Training_emphysemaClassificationPhenotypes.csv` |
| `--training_col_idx` | column indexes (0-based and comman separated) for the LH quantities in the training dataset | `1,6` |

Source: [cip_python/phenotypes/emphysema_severity.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/emphysema_severity.py)

## fissure_phenotypes

Computes how complete the lung fissures are.

```bash
python -m cip_python.phenotypes.fissure_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_lm` | Lung lobe segmentation mask. | required |
| `--out_csv` | Output csv file in which to store the computed dataframe | required |
| `--cid` | Case id | required |
| `--down` | The amount by which to downsample the surface points before computing the TPS (1 -\> no downsampling, 2 -\> half the points will be used, etc). This option is irrelevant if completeness type is set to count. | `1.0` |
| `--type` | Either surface, in which case the surface area of the lobe boundaries and fissure regions will be compared, or count, in which case only the voxel counts of the boundary and fissure regions will be compared. | `surface` |
| `--lop` | Left oblique points file (vtk). If specified, the surface defined by these points will override the surface defined in the label map image. |  |
| `--rop` | Right oblique points file (vtk). If specified, the surface defined by these points will override the surface defined in the label map image. |  |
| `--rhp` | Right horizontal points file (vtk). If specified, the surface defined by these points will override the surface defined in the label map image. |  |
| `--alpha` | alpha parameter for vtkDelaunay filter. Only relevant if vtkPolyData are passed for fissure definition. |  |
| `--detail` | csv output file name of voxel-by-voxel information for all lobe boundary points considered. |  |
| `--ray_tol` | A particle mesh point must be within this distance of the lobe boundary to be considered fissure. If fissure point polydata are not being used to define the fissure surface, this parameter is irrelevant. |  |

Source: [cip_python/phenotypes/fissure_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/fissure_phenotypes.py)

## format_cardiac_phenotypes

Selects the heart and the great vessels from a table of TotalSegmentator phenotypes.

```bash
python -m cip_python.phenotypes.format_cardiac_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | Input csv file | required |

Source: [cip_python/phenotypes/format_cardiac_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/format_cardiac_phenotypes.py)

## fractal_dimension_phenotypes

Computes the fractal dimension and the lacunarity of the structures of a label map.

```bash
python -m cip_python.phenotypes.fractal_dimension_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_lm`, `-in_lm` | Input label map containing structures of interest | required |
| `--out_csv`, `-out_csv` | Output csv file in which to store the computed dataframe | required |
| `--cid`, `-cid` | Case id | required |
| `--num_offsets`, `-num_offsets` | Number of offsets to use for fractal dimension computation. If set to 1 (default value), no offsets are generated. If greater than 1, then generate evenly spaced offsets along EACH axis and use the lowest box count for each scale. Please note that time increases are exponential! | `1` |
| `-r` | Chest regions. Should be specified as a common-separated list of string values indicating the desired regions over which to compute the phenotypes. E.g. LeftLung,RightLung would be a valid input. |  |
| `-t` | Chest types. Scd phhould be specified as a common-separated list of string values indicating the desired types over which to compute the phenotypes. E.g.: Vessel,NormalParenchyma would be a valid input. |  |
| `-p` | Chest region-type pairs. Should be specified as a common-separated list of string values indicating what region-type pairs over which to compute phenotypes. For a given pair, the first entry is interpreted as the chest region, and the second entry is interpreted as the chest type. E.g. LeftLung,Vessel would be a valid entry. Note that region-type pairs are interpreted differently in the case of the TypeFrac phenotype. In that case, the specified pair is used to compute the fraction of the chest type within the chest region. |  |

Source: [cip_python/phenotypes/fractal_dimension_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/fractal_dimension_phenotypes.py)

## gas_trapping

Computes gas trapping from an inspiratory and an expiratory CT, with registration.

> **Note:** It needs ANTSJacobian from ANTs and c3d from Convert3D. In versions before December 2026, its regions were not the lung and its thirds.

```bash
python -m cip_python.phenotypes.gas_trapping --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | case ID for inspiratory image |  |
| `-e` | case ID for expiratory image |  |
| `-s` | sigma for initial smoothing | `1` |
| `-r` | initial upsampling/downsampling rate | `1` |
| `-o` | output CSV file for gas trapping phenotpyes |  |
| `--tmpDir` | temporary directory |  |
| `--dataDir` | data directory for the case IDs |  |

Source: [cip_python/phenotypes/gas_trapping.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/gas_trapping.py)

## nodule_phenotypes

Segments a nodule and computes its intensity, shape, texture and surroundings.

> **Note:** `--par_feat` and `--compute_all` stop with an error now. Choose the other groups of features one by one.

```bash
python -m cip_python.phenotypes.nodule_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct` | Input CT file |  |
| `--xml` | XML file containing nodule information for the input ct. |  |
| `--cid` | Case ID to use otherwise it is guess from filename (not recommended) |  |
| `--coords` | coordinates of the nodule if xml is not provided (LPS coordinates) |  |
| `--type` | type of nodule if xml is not provided |  |
| `--n_lm` | Nodule labelmap. If labelmap exists, it will be used for analysis. Otherwise, nodule will be segmented first. |  |
| `--max_rad` | Maximum radius (mm) for the lesion. Recommended: 30 mm for humans and 3 mm for small animals | `30.0` |
| `--th` | Threshold value for nodule segmentation. All the voxels above the threshold will be considered nodule) |  |
| `--par_lm` | Partial lung labelmap. If labelmap exists, it will be used for parenchyma analysis. Otherwise, labelmap will be created first. |  |
| `--subtypes_lm` | Subtypes labelmap to use for parenchyma analysis. |  |
| `--out_csv` | CSV file to save nodule analysis. |  |
| `--compute_all` (flag) | Set this flag to compute all features of all classes. If not setting this flag, select features to be computed. |  |
| `--fos_feat` | First Order Statistics features. For computation of all fos features indicate all. |  |
| `--ms_feat` | Morphology and Shape features. For computation of all ms features indicate all. |  |
| `--glcm_feat` | Gray-Level Co-ocurrence Matrices features. For computation of all glcm features indicate all. |  |
| `--glrl_feat` | Gray-Level Run Length features. For computation of all glrl features indicate all. |  |
| `--renyi_dim` | Renyi Dimensions. For computation of all renyi dimensions indicate all. |  |
| `--geom_meas` | Geometrical Measures. For computation of all renyi dimensions indicate all. |  |
| `--par_feat` | Parenchymal volume features. For computation of all features indicate all. |  |
| `--centroid_sphere_rad` | Radius(es) for Sphere computation computed from the centroid of the nodule. |  |
| `--boundary_sphere_rad` | Radius(es) for Sphere computation computed from the boundary of the nodule surface. |  |
| `--tmp` | Temp directory for saving computed labelmaps. |  |

Source: [cip_python/phenotypes/nodule_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/nodule_phenotypes.py)

## parenchyma_phenotypes

Computes densities, percentiles, volume and mass for the regions of a label map.

```bash
python -m cip_python.phenotypes.parenchyma_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct`, `-in_ct` | Input CT file | required |
| `--in_lm`, `-in_lm` | Input label map containing structures of interest | required |
| `--out_csv`, `-out_csv` | Output csv file in which to store the computed dataframe | required |
| `--cid`, `-cid` | Case id | required |
| `-r` | Chest regions. Should be specified as a common-separated list of string values indicating the desired regions over which to compute the phenotypes. E.g. LeftLung,RightLung would be a valid input. |  |
| `-t` | Chest types. Scd phhould be specified as a common-separated list of string values indicating the desired types over which to compute the phenotypes. E.g.: Vessel,NormalParenchyma would be a valid input. |  |
| `-p` | Chest region-type pairs. Should be specified as a common-separated list of string values indicating what region-type pairs over which to compute phenotypes. For a given pair, the first entry is interpreted as the chest region, and the second entry is interpreted as the chest type. E.g. LeftLung,Vessel would be a valid entry. Note that region-type pairs are interpreted differently in the case of the TypeFrac phenotype. In that case, the specified pair is used to compute the fraction of the chest type within the chest region. |  |

Source: [cip_python/phenotypes/parenchyma_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/parenchyma_phenotypes.py)

## parenchyma_phenotypes_progression

Compares the parenchyma of the same person in two CT images.

```bash
python -m cip_python.phenotypes.parenchyma_phenotypes_progression --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--in_ct1`, `-in_ct1` | Input CT file in time 1 | required |
| `--in_ct2`, `-in_ct2` | Input CT file in time 2 | required |
| `--in_lm1`, `-in_lm1` | Input label map containing structures of interest in time 1 | required |
| `--in_lm2`, `-in_lm2` | Input label map containing structures of interest in time 2 | required |
| `--out_csv`, `-out_csv` | Output csv file in which to store the computed dataframe | required |
| `--cid`, `-cid` | Case id | required |
| `-r` | Chest regions. Should be specified as a common-separated list of string values indicating the desired regions over which to compute the phenotypes. E.g. LeftLung,RightLung would be a valid input. |  |
| `-t` | Chest types. Scd phhould be specified as a common-separated list of string values indicating the desired types over which to compute the phenotypes. E.g.: Vessel,NormalParenchyma would be a valid input. |  |
| `-p` | Chest region-type pairs. Should be specified as a common-separated list of string values indicating what region-type pairs over which to compute phenotypes. For a given pair, the first entry is interpreted as the chest region, and the second entry is interpreted as the chest type. E.g. LeftLung,Vessel would be a valid entry. Note that region-type pairs are interpreted differently in the case of the TypeFrac phenotype. In that case, the specified pair is used to compute the fraction of the chest type within the chest region. |  |

Source: [cip_python/phenotypes/parenchyma_phenotypes_progression.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/parenchyma_phenotypes_progression.py)

## totalsegmentator_phenotypes

Computes the parenchyma phenotypes for the structures that TotalSegmentator segments.

```bash
python -m cip_python.phenotypes.totalsegmentator_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--task` | Kind of label map. Values: `total`, `bone_tissue`, `aortic_branches`. | `total` |
| `--in_ct`, `-in_ct` | Input CT file | required |
| `--in_lm`, `-in_lm` | Input label map with the structures | required |
| `--out_csv`, `-out_csv` | Output csv file | required |
| `--cid`, `-cid` | Case id | required |
| `-r` | Names of the structures, separated by commas. By default, all those in the label map. |  |

Source: [cip_python/phenotypes/totalsegmentator_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/totalsegmentator_phenotypes.py)

## vasculature_phenotypes

Computes the blood volume of the lung vessels by size, from vessel particles.

```bash
python -m cip_python.phenotypes.vasculature_phenotypes --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | VTK vessel particle filename |  |
| `--out_csv` | Output csv file in which to store the computed dataframe (ex: cid\_vascularePhenotype.csv) |  |
| `--cid` | The database case ID |  |
| `-r` | Chest regions. Should be specified as a common-separated list of string values indicating the desired regions over which to compute the phenotypes. E.g. LeftLung,RightLung would be a valid input. |  |
| `-t` | Chest types. Should be specified as a common-separated list of string values indicating the desired types over which to compute the phenotypes. E.g.: Vessel,NormalParenchyma would be a valid input. |  |
| `-p` | Chest region-type pairs. Should be specified as a common-separated list of string values indicating what region-type pairs over which to compute phenotypes. For a given pair, the first entry is interpreted as the chest region, and the second entry is interpreted as the chest type. E.g. LeftLung,Vessel would be a valid entry. Note that region-type pairs are interpreted differently in the case of the TypeFrac phenotype. In that case, the specified pair is used to compute the fraction of the chest type within the chest region. |  |
| `--radius_name` | Array name with the radius information (optional). If this is not provided the radius will be computed from the scale information. |  |
| `--filter_scale` (flag) | Used alongside --radius\_name option. Uses scale info to compute phenotypes filtering particles that are out of ratio compare to dnn sizing (Flag) |  |
| `--old_interparticle_distance` (flag) | Calculates interparticle distance from 5000 random particles. This mode is deprecated, now it uses all particles. (Flag) |  |
| `--legacy_phenotypes` (flag) | Revert to legacy phenotype convention that did not include finer increments of BV and BS metrics |  |
| `--sum_operator` (flag) | Integrate volume and surface as sume of particle points instead of using a kernel density and a quadrature method |  |
| `-s` | Spacing of the volume that was used to generate the particles (optional). This information is used if the spacing field of the particle's FieldData is not present. |  |
| `--out_plot` | Output png file with plots of the blood volume profiles (ex: cid\_vascularePhenotypePlot.png) |  |

Source: [cip_python/phenotypes/vasculature_phenotypes.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/phenotypes/vasculature_phenotypes.py)
