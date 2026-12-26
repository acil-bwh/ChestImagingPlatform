# Phenotypes

The phenotypes are the measurements that CIP computes. This page has the meaning and units of each one. The [workflows](workflows.md) explain how to compute them.

Every program writes a CSV file, and every function of `cip_python.api` returns the same table as a pandas `DataFrame`. The table has one row for each region, type or pair, with these columns before the phenotypes: information about the computer and the date (the column `Version` has no value yet), `CID` with the case ID, `Region` and `Type`.

- `WildCard` in the column `Region` or `Type` means that the row has any region or any type.
- If you don't choose regions or types, the programs use those in the label map.
- To compute only some phenotypes, give their names: `names=["LAA950", "Volume"]` in Python. The others are empty.

## Parenchyma

Program: [parenchyma_phenotypes](reference/programs-phenotypes.md#parenchyma_phenotypes). Function: `api.compute_parenchyma_phenotypes`.

| Phenotype | Meaning | Units |
| --- | --- | --- |
| `LAA950`, `LAA925`, `LAA910`, `LAA905`, `LAA900`, `LAA875`, `LAA856` | Low attenuation area: part of the region with less than -950 HU, -925 HU and so on. `LAA950` in inspiration measures emphysema, and `LAA856` in expiration measures gas trapping | Fraction from 0 to 1 |
| `HAA700`, `HAA600`, `HAA500`, `HAA250` | High attenuation area: part of the region with more than -700 HU, -600 HU and so on | Fraction from 0 to 1 |
| `Perc10`, `Perc15` | Percentiles 10 and 15 of the intensity | HU |
| `HUMean`, `HUStd`, `HUMode`, `HUMedian`, `HUMin`, `HUMax` | Statistics of the intensity | HU |
| `HUKurtosis`, `HUSkewness` | Shape of the distribution of the intensity | |
| The same names with `950`, such as `HUMean950` | The same statistics, only of the voxels below -950 HU | |
| The same names with `500`, such as `HUMean500` | The same statistics, only of the voxels below -500 HU | |
| `Volume` | Volume of the region | Litres |
| `Mass` | Mass of the region, estimated from the intensity | Grams |
| `TypeFrac` | Part of a region that has a type, for example the fraction of the left lung with paraseptal emphysema. It needs a region and type pair | Fraction from 0 to 1 |

[parenchyma_phenotypes_progression](reference/programs-phenotypes.md#parenchyma_phenotypes_progression) computes these names for two aligned CT images of the same person.

## Fractal dimension

Program: [fractal_dimension_phenotypes](reference/programs-phenotypes.md#fractal_dimension_phenotypes). Function: `api.compute_fractal_dimension_phenotypes`.

The fractal dimension measures how complex the shape of a structure is, and the lacunarity measures how irregular its gaps are.

| Phenotype | Meaning |
| --- | --- |
| `FDbc_pos`, `FDbc_neg` | Dimension by box counting |
| `FDid_pos`, `FDid_neg` | Information dimension |
| `FDrenyi_pos`, `FDrenyi_neg` | Rényi dimension |
| `Lacunaritybc_...`, `Lacunarityid_...`, `Lacunarityrenyi_...` | Lacunarity of each of them |

The names with `_pos` are for the structure, and those with `_neg` for the rest of the region.

## Body composition

Program: [body_composition_phenotypes](reference/programs-phenotypes.md#body_composition_phenotypes). Function: `api.compute_body_composition_phenotypes`.

| Phenotype | Meaning | Units |
| --- | --- | --- |
| `AxialCSA`, `CoronalCSA`, `SagittalCSA` | Area of the structure in each plane | mm² |
| `HUMean`, `HUStd`, `HUMode`, `HUMedian`, `HUMin`, `HUMax`, `HUKurtosis`, `HUSkewness` | Statistics of the intensity | HU |
| The same names with `lean`, such as `leanAxialCSA` | The same, only for the voxels between -50 and 90 HU, which are lean muscle | |

## Vessels

Program: [vasculature_phenotypes](reference/programs-phenotypes.md#vasculature_phenotypes). Function: `api.compute_vasculature_phenotypes`.

They are computed from vessel particles. The size of each vessel is its cross-sectional area.

| Phenotype | Meaning | Units |
| --- | --- | --- |
| `TBV` | Total blood volume of the vessels | mm³ |
| `BV1` to `BV10` | Blood volume of the vessels of less than 1 mm², 2 mm² and so on. `BV5` is the usual measure of the small vessels | mm³ |
| `BV5_10`, `BV10_15`, ..., `BV85_90` | Blood volume of the vessels between two sizes | mm³ |
| `TBS`, `BS1` to `BS10`, `BS5_10`, ..., `BS85_90` | The same, for the surface of the vessels | mm² |

## Airways

Program: [airway_phenotypes](reference/programs-phenotypes.md#airway_phenotypes). Function: `api.compute_airway_phenotypes`.

They are computed from airway particles that `ComputeAirwayWallFromParticles` has measured. The values are the means of the particles of each region or generation.

| Phenotype | Meaning | Units |
| --- | --- | --- |
| `innerRadius`, `outerRadius` | Radius of the lumen, and of the outside of the wall | mm |
| `wallThickness` | Thickness of the wall | mm |
| `innerPerimeter`, `outerPerimeter` | Perimeters | mm |
| `innerArea`, `outerArea`, `wallArea` | Areas of the lumen, of the whole airway and of the wall | mm² |
| `wallAreaPerc` | Area of the wall, as a percent of the whole airway | % |
| `Pi10`, `Pi15` | Square root of the wall area of a theoretical airway with an internal perimeter of 10 or 15 mm, from a linear regression | mm |
| `wallIntensity`, `peakWallIntensity`, `innerWallIntensity`, `outerWallIntensity` | Intensity of the wall | HU |
| `power` | Mean of the signal power that the wall detection computes | |
| `numPointsTotal`, `numPointsAfterExclusion` | Particles in the region, and particles that were valid for the measurement | |

The wall can be measured with three methods: full width at half maximum (`FWHM`), zero crossing (`ZC`) and phase congruency (`PC`). By default the regression of Pi10 and Pi15 uses the airways with an internal perimeter between 7.5 and 25 mm.

## Bronchiectasis

Program: [bronchiectasis](reference/programs-phenotypes.md#bronchiectasis). It compares the radius of each airway with its artery, for all the airways and for those next to arteries of more than 5, 10, 20 and 30 mm².

| Phenotype | Meaning |
| --- | --- |
| `NPoints` | Points that were compared |
| `meanRatio`, `stdRatio` | Mean and standard deviation of the ratio between airway and artery |
| `meanBgt<area>`, `stdBgt<area>` | The same, for the arteries above that area |
| `Bpercgt<area>` | Percent with a ratio above 1, which is a sign of bronchiectasis |
| `intBgt<area>`, `intCSAgt<area>` | How much the ratio is above 1, and the distribution of the sizes |

## Fissures

Program: [fissure_phenotypes](reference/programs-phenotypes.md#fissure_phenotypes). Function: `api.compute_fissure_phenotypes`.

`Completeness` is the fraction of the border between two lobes where there is a visible fissure, from 0 to 1. There is one value for the left oblique, right oblique and right horizontal fissures.

## Lung deformation

Program: [biomechanical_phenotypes](reference/programs-phenotypes.md#biomechanical_phenotypes). Function: `api.compute_biomechanical_phenotypes`.

They come from the registration of two images, usually in inspiration and expiration.

| Phenotype | Meaning |
| --- | --- |
| `JMean`, `JStd`, `JMode`, `JMedian`, `JMin`, `JMax`, `JKurtosis`, `JSkewness` | Statistics of the Jacobian, the change of volume. More than 1 is expansion and less than 1 is contraction |
| `JMean_gtOne`, `JMean_ltOne` | Mean of the Jacobian where there is expansion, and where there is contraction |
| `ADIMean`, `ADIStd`, ... | Statistics of the anisotropic deformation index, how different the deformation is in each direction |
| `SRIMean`, `SRIStd`, ... | Statistics of the slab-rod index, from 0 to 1, the kind of anisotropy |

## Emphysema severity

Program: [emphysema_severity](reference/programs-phenotypes.md#emphysema_severity). From the fractions of normal lung, paraseptal, panlobular and three grades of centrilobular emphysema, it computes a single severity index (`S`). The path from normal to severe comes from the training data of `Resources/EmphysemaSeverity`.

## Diaphragm

Program: [diaphragm_thickness](reference/programs-phenotypes.md#diaphragm_thickness). It computes the mean, standard deviation, minimum, maximum and percentiles of the thickness of the diaphragm in mm, from [diaphragm particles](reference/programs-particles.md#diaphragm_particles). All the columns have the name `leftLung`, so use it for one side at a time.

## Nodules

Program: [nodule_phenotypes](reference/programs-phenotypes.md#nodule_phenotypes). It computes these groups for the nodule, and for spheres around it:

| Group | Option | Phenotypes |
| --- | --- | --- |
| Intensity | `--fos_feat` | Voxel count, gray levels, energy, entropy, minimum, maximum, mean, median, range, mean deviation, root mean square, standard deviation, ventilation heterogeneity, skewness, kurtosis, variance, uniformity, `LAA950Perc`, `LAA910Perc`, `LAA856Perc` |
| Shape | `--ms_feat` | Volume, surface area, ratio of surface and volume, two measures of compactness, maximum diameter, spherical disproportion, sphericity |
| Texture, co-occurrence matrix | `--glcm_feat` | Autocorrelation, cluster prominence, shade and tendency, contrast, correlation, entropy, energy, homogeneity, dissimilarity and others |
| Texture, run lengths | `--glrl_feat` | Short and long run emphasis, gray level and run length non-uniformity, run percentage, and emphasis of low and high gray levels |
| Rényi dimensions | `--renyi_dim` | Box counting, information and correlation dimensions |
| Geometry | `--geom_meas` | Surface, volume and their ratio, with the intensity as a fourth dimension |
| Surrounding lung | `--par_feat` | Volume of each type of emphysema around the nodule. It stops with an error now, and `--compute_all` too |

## Structures of TotalSegmentator

Program: [totalsegmentator_phenotypes](reference/programs-phenotypes.md#totalsegmentator_phenotypes). Function: `api.compute_total_segmentator_phenotypes`. They are the same phenotypes as [the parenchyma](#parenchyma), for each structure. [format_cardiac_phenotypes](reference/programs-phenotypes.md#format_cardiac_phenotypes) then selects those of the heart and the great vessels.

## Add a phenotype

The phenotype classes are in `cip_python.phenotypes`, and derive from `Phenotypes`. To add one:

1. Create a class that derives from `Phenotypes`.
2. Return the names of the phenotypes in `declare_pheno_names`, and the name of the case in `get_cid`.
3. In `execute`, call `self.add_pheno([region, type], name, value)` for each value, and return `self._df`.

The columns with the date and the computer are added for you, and `to_csv` writes the table.
