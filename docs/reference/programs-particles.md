<!-- Written by Documentation/generate_reference.py. Don't edit it by hand. -->

# Particle programs

See [all the Python programs](python-tools.md).

## airway_particles

Samples airway particles in a CT with Teem `puller`.

```bash
python -m cip_python.particles.airway_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | input CT scan | required |
| `-m` | input mask for seeding |  |
| `-p` | input particle points to initialize (if not specified a per-voxel approach is used) |  |
| `-o` | output particles (vtk format) | required |
| `-t` | tmp directory. if not provided, it creates a tmp system dir |  |
| `-s` | max scale \[default: %(default)s)\] | `6.0` |
| `-r` | down sampling rate (\>=1) \[default: %(default)s\] | `1.0` |
| `-n` | number of scale volumes \[default: %(default)s\] | `6` |
| `--lth` | live threshold (\>0) \[default: %(default)s\] | `135.705` |
| `--sth` | seed threshold (\>0) \[default: %(default)s\] | `125.155` |
| `--minI` | min intensity for feature \[default: %(default)s\] | `-1100` |
| `--maxI` | max intensity for feature \[default: %(default)s\] | `-500` |
| `--perm` (flag) | Permissive mode enable. Allow volumes of different shapes and origin |  |

Source: [cip_python/particles/airway_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/particles/airway_particles.py)

## diaphragm_particles

Samples diaphragm particles in a CT with Teem `puller`.

```bash
python -m cip_python.particles.diaphragm_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | input CT scan |  |
| `-m` | input mask for seeding |  |
| `-o` | output particles (vtk format) |  |
| `-t` | tmp directory |  |
| `-s` | max scale | `3.0` |
| `-r` | down sampling rate (\>=1) | `1.0` |
| `-n` | number of scale volumes | `3` |
| `--lth` | live threshold (\<0) | `-100` |
| `--sth` | seed threshold (\<0) | `-80` |
| `--minI` | min intensity for feature | `-200` |
| `--maxI` | max intensity for feature | `200` |

Source: [cip_python/particles/diaphragm_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/particles/diaphragm_particles.py)

## fissure_particles

Samples fissure particles in a CT with Teem `puller`.

```bash
python -m cip_python.particles.fissure_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ict` | Input CT scan |  |
| `--ilm` | Input mask for seeding |  |
| `--op` | Output particles (vtk format) |  |
| `--tmp` | Temp directory in which to store intermediate files |  |
| `--scale` | The scale of the fissure to consider in scale space. | `0.9` |
| `--rate` | Down sampling rate. Must be greater than or equal to 1.0 (default 1.0) | `1.0` |
| `--lth` | Threshold to use when pruning particles during population control. Must be less than zero | `-15` |
| `--sth` | Threshold to use when initializing particles. Must be less than zero | `-45` |
| `--min_int` | Histogram equilization will be applied to enhance the fissure features within the range \[min\_int, max\_int\] | `-920` |
| `--max_int` | Histogram equilization will be applied to enhance the fissure features within the range \[min\_int, max\_int\] | `-400` |
| `--iters` | Number of algorithm iterations (default 100) | `100` |
| `--per_voxel_init` (flag) | Inititalize seeding one particle per voxel in the input seeding mask |  |
| `--perm` (flag) | Allow mask and CT volumes to have different shapes or meta data |  |

Source: [cip_python/particles/fissure_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/particles/fissure_particles.py)

## multires_airway_particles

Samples airway particles at several resolutions.

```bash
python -m cip_python.particles.multires_airway_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ct_file` | The CT file on which to run particles |  |
| `--out_file` | The output particles file name (with .vtk extension) |  |
| `--mask_file` | Mask file name. Particles execution will be restricted to the region in this mask |  |
| `--tmp_dir` | The temporary directory in which to store intermediate files | `/var/tmp/` |
| `--live_thresh` | The live threshold | `45.0` |
| `--seed_thresh` | The seed threshold | `45.0` |
| `--max_scale` | Max scale to consider | `10.0` |
| `--levels` | Number of resolution levels to use | `2` |

Source: [cip_python/particles/multires_airway_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/particles/multires_airway_particles.py)

## multires_vessel_particles

Samples vessel particles at several resolutions.

```bash
python -m cip_python.particles.multires_vessel_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--ct_file` | The CT file on which to run particles |  |
| `--out_file` | The output particles file name (with .vtk extension) |  |
| `--mask_file` | Mask file name. Particles execution will be restricted to the region in this mask |  |
| `--tmp_dir` | The temporary directory in which to store intermediate files | `/var/tmp/` |
| `--live_thresh` | The live threshold | `45.0` |
| `--seed_thresh` | The seed threshold | `45.0` |
| `--max_scale` | Max scale to consider | `10.0` |
| `--levels` | Number of resolution levels to use | `2` |

Source: [cip_python/particles/multires_vessel_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/particles/multires_vessel_particles.py)

## transfer_particles_region_type_values

Copies the labels of a particle file to the nearest particles of another one.

```bash
python -m cip_python.particles.transfer_particles_region_type_values --help
```

| Option | Description | Default |
| --- | --- | --- |
| `--up` | Unlabeled particles |  |
| `--lp` | Labeled particles |  |
| `--op` | Output particles |  |
| `--n` | For a given particle in the unlabeled data set, this is the number of candidate particles in the labeled data set to consider as possible matches. The best match in terms of distance and orientation will be used to transfer the label | `5` |
| `--dist` | A particle in the labeled data set must be at least this close (in mm) to a particle in the unlabeled data set to be considered for label transfer | `1.0` |
| `--vat` | Vessel angle threshold (in degrees). The orientation of a candidated labeled particle must deviate by no more than this amount to be considered for label transfer. |  |
| `--fat` | Fissure angle threshold (in degrees). The orientation of a candidated labeled particle must deviate by no more than this amount to be considered for label transfer |  |
| `--aat` | Airway angle threshold (in degrees). The orientation of a candidated labeled particle must deviate by no more than this amount to be considered for label transfer |  |
| `--st` | Scale difference threshold. The difference in scale between a candidated labeled particle and an unlabeled particle must be no greater than this amount to be considered for label transfer |  |

Source: [cip_python/particles/transfer_particles_region_type_values.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/particles/transfer_particles_region_type_values.py)

## vessel_particles

Samples vessel particles in a CT with Teem `puller`.

```bash
python -m cip_python.particles.vessel_particles --help
```

| Option | Description | Default |
| --- | --- | --- |
| `-i` | input CT scan |  |
| `-m` | input mask for seeding |  |
| `-p` | input particle points to initialize (if not specified a per-voxel approach is used) |  |
| `-o` | output particles (vtk format) |  |
| `-t` | tmp directory |  |
| `-s` | max scale \[default: %(default)s)\] | `6.0` |
| `-r` | down sampling rate (\>=1) \[default: %(default)s\] | `1.0` |
| `-n` | number of scale volumes \[default: %(default)s\] | `10` |
| `--lth` | live threshold (\<0) \[default: %(default)s\] | `-95.0` |
| `--sth` | seed threshold (\<0) \[default: %(default)s\] | `-70.0` |
| `--minI` | min intensity for feature \[default: %(default)s\] | `-800` |
| `--maxI` | max intensity for feature \[default: %(default)s\] | `400` |

Source: [cip_python/particles/vessel_particles.py](https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/cip_python/particles/vessel_particles.py)
