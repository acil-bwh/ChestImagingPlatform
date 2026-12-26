# Benchmarks

`run_benchmarks.py` measures the time and the memory of 10 tools and 7 Python functions, with a synthetic CT of
512×512×400 voxels and its label map. It takes about 2 minutes with one repetition, and needs 4 GB of memory:

    export CIP_PATH="$PWD/build/linux-release/bin"
    python benchmarks/run_benchmarks.py --repetitions 1

Times depend on the computer. To know if a change makes something slower, measure before and after it in the same
one, with nothing else running, and repeat the measurement if the difference is small:

    python benchmarks/run_benchmarks.py --out before.csv
    python benchmarks/run_benchmarks.py --compare before.csv

`before.csv` and `after.csv` are the measurements of the performance changes of December 2026, in a virtual machine
with 4 cores and Ubuntu 24.04. Each value is the best of 3 repetitions, except one for the phenotypes in `before.csv`
and two for the Python distance map. The times include reading and writing the images.

| Case | Before | After |
| --- | --- | --- |
| ExtractChestLabelMap | 2.0 s, 0.9 GB | 0.9 s, 0.5 GB |
| GetStructuresInLabelMap | 1.6 s, 0.9 GB | 0.4 s, 0.3 GB |
| ComputeIntensityStatistics | 25.3 s, 1.1 GB | 0.5 s, 0.5 GB |
| ComputeCrossSectionalArea | 1.6 s, 0.9 GB | 0.5 s, 0.3 GB |
| PerformMorphological | 1.4 s, 0.2 GB | 1.3 s, 0.1 GB |
| CropLung | 2.5 s, 1.1 GB | 1.3 s, 0.8 GB |
| ComputeDistanceMap | 25.5 s, 1.8 GB | 16.3 s, 1.8 GB |
| ResampleCT | 4.0 s, 0.7 GB | 3.9 s, 0.7 GB |
| GeneratePartialLungLabelMap | 36.7 s, 1.1 GB | 18.9 s, 1.2 GB |
| ComputeFeatureStrength | 13.8 s, 1.1 GB | 13.4 s, 1.1 GB |
| python: region masks | 16.5 s, 1.2 GB | 3.0 s, 0.8 GB |
| python: parenchyma phenotypes | 181.0 s, 2.0 GB | 2.3 s, 0.8 GB |
| python: parenchyma phenotypes, whole lung | 25.7 s, 1.8 GB | 2.0 s, 0.8 GB |
| python: body composition phenotypes | 83.0 s, 1.9 GB | 2.2 s, 0.8 GB |
| python: intensity statistics | 2.4 s, 0.9 GB | 1.2 s, 0.8 GB |
| python: crop lung | 1.2 s, 0.9 GB | 1.2 s, 0.9 GB |
| python: distance map | 35.8 s, 6.3 GB | 28.7 s, 3.0 GB |

Two other things were measured and not changed:

- In the pipeline of vessel particles, 91% of the time is in `puller`, which is part of Teem. Writing fewer
  intermediate files would not make a difference.
- `ComputeFeatureStrength` has filters with the threading model that ITK had before its version 5. They are still
  supported, and with 4 cores the tool is 2.6 times faster than with one.
