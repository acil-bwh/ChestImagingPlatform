<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Pipelines of the Scripts folder

See [all the Python programs](python-tools.md).

## cip_compute_airway_particles

Airway particle pipeline, with the same structure as the one for vessels.

```bash
python Scripts/cip_compute_airway_particles.py --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` |  | required |
| `-l` |  | required |
| `-o` |  | required |
| `--tmpDir` |  | required |
| `-r` |  | required |
| `--liveTh` |  | `100` |
| `--seedTh` |  | `80` |
| `-s` |  | `0` |
| `--crop` |  | `0` |
| `--rate` | Downsampling of original CT volume along z-direction | `1` |
| `--downsamplerate` | Downsampling to perform during particles extraction. Recommended if structures are large | `1` |
| `--minscale` |  | `0.7` |
| `--maxscale` |  | `4` |
| `--init` |  | `Frangi` |
| `-airwaymask` |  |  |
| `--multires` (flag) |  |  |
| `--justparticles` (flag) |  |  |
| `--cleanCache` (flag) |  |  |
| `--ctKernel` |  |  |
| `--seed` |  |  |
| `--no_wall_peeling` (flag) |  |  |

Source: [Scripts/cip_compute_airway_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/Scripts/cip_compute_airway_particles.py)

## cip_compute_vessel_particles

Vessel particle pipeline: crop, distance to the wall, vesselness, mask and particles for each region.

> **Note:** The regions are separated by commas.

```bash
python Scripts/cip_compute_vessel_particles.py --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` |  | required |
| `-l` |  | required |
| `-o` |  | required |
| `--tmpDir` |  | required |
| `-r` |  | required |
| `--liveTh` |  | `-90` |
| `--seedTh` |  | `-70` |
| `-s` |  | `0` |
| `--crop` |  | `0` |
| `--rate` |  | `1` |
| `--minscale` |  | `0.7` |
| `--maxscale` |  | `4` |
| `--init` | Initialization method. Options: Frangi \| Threshold \| StrainEnergy \| VesselMask \| VesselProbability | `Frangi` |
| `--vmask` | Vessel mask image. To be specified if VesselMask is chosen as initialization method |  |
| `--vprob` | Vessel probability image. To be specified if VesselProbability is chosen as initialization method |  |
| `--dwall` | Distance from wall (in mm) to exclude for the vessel extraction to avoid chest wall artifacts | `2.0` |
| `--vesselness_th` | Threshold to generate the vesselness map. To be specified for Frangi, StrainEnergy,and VesselProbability initialization methods | `0.38` |
| `--resampling` | Resampling method for CT image: linear, cubic, registration (demons-based approach), hybrid (registration + cubic). Values: `Linear`, `Cubic`, `Registration`, `Hybrid`. | `Linear` |
| `--multires` (flag) |  |  |
| `--justparticles` (flag) |  |  |
| `--cleanCache` (flag) |  |  |
| `--perm` (flag) | If set, it allows volumes to have different shapes (false is safer) |  |
| `--heqDir` | Optional. Path to directory to save histogram equalization image (for Frangi, StrainEnergy, and VesselProbability initialization methods). |  |

Source: [Scripts/cip_compute_vessel_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/Scripts/cip_compute_vessel_particles.py)

## cip_registration

Registers two cases with ANTs: affine and elastic steps, with optional masks.

> **Note:** It needs ANTs, and it expects files called `CASE.nhdr` and `CASE_partialLungLabelMap.nhdr` in the data folder.

```bash
python Scripts/cip_registration.py --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-f` | case ID for fixed image |  |
| `-m` | case ID for moving image |  |
| `-s` | sigma for initial smoothing | `1` |
| `-r` | initial upsampling/downsampling rate | `0.5` |
| `--tmpDir` | temporary directory |  |
| `--dataDir` | data directory for the case IDs |  |
| `-d` (flag) | delete cache in temp directory |  |
| `-a` (flag) | run affine |  |
| `-e` (flag) | run elastic |  |
| `-b` (flag) | compute body mask for affine registration step |  |
| `-l` (flag) | employs lung mask for elastic registration step |  |
| `--bTh` | body intesity threshold | `0` |
| `--fast` (flag) | fast (less accurate) registration |  |
| `--resampledOut` (flag) | produce resample outputs into the fixed and moving image space |  |
| `--generate_tfm` (flag) | generate .tfm transformation file and corresponding xml file |  |

Source: [Scripts/cip_registration.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/Scripts/cip_registration.py)
