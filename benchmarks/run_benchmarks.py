"""Measure the time and the memory of the slowest steps of CIP.

    export CIP_PATH="$PWD/build/linux-release/bin"
    python benchmarks/run_benchmarks.py --out new.csv --compare old.csv

The images are synthetic, with the size of a chest CT, and they are always the
same. Each case runs in its own process several times, and the table has the
shortest time and the largest memory. Compare only tables that were measured
in the same computer.
"""
import argparse
import csv
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from cip_python import api
from cip_python.utils.tool_runner import find_tool

SIZE = (512, 512, 400)
SPACING = (0.7, 0.7, 0.8)

PYTHON_SETUP = """
import sys
import numpy as np
from cip_python import api
ct = api.Volume.read(sys.argv[1])
labels = api.Volume.read(sys.argv[2])
"""

# Command line tools, with the names of the files between braces
TOOLS = {
    "ExtractChestLabelMap": "-i {lm} -o {out}.nrrd -r LeftLung,RightLung",
    "GetStructuresInLabelMap": "-i {lm}",
    "ComputeIntensityStatistics": "-c {ct} -l {lm} -o {out}.csv",
    "ComputeCrossSectionalArea": "-i {lm} -o {out}.csv",
    "PerformMorphological": "-i {slab_lm} -o {out}.nrrd --all --dilate",
    "CropLung": "--ict {ct} --ilm {lm} --cipr LeftLung --oct {out}.nrrd "
                "--olm {out}_lm.nrrd",
    "ComputeDistanceMap": "-l {lm} -d {out}.nrrd -p",
    "ResampleCT": "--ict {ct} --destct {ct} --oct {out}.nrrd "
                "--itx {transform}",
    "GeneratePartialLungLabelMap": "--ict {ct} -o {out}.nrrd",
    "ComputeFeatureStrength": "-i {slab_ct} -o {out}.nrrd --std 0.7,4,4",
}

PYTHON = {
    "region masks": """
from cip_python.utils import RegionTypeParser
parser = RegionTypeParser(labels.array)
for region in (1, 2, 3, 9, 10, 11, 12, 13, 14):
    parser.get_mask(chest_region=region)
parser.get_mask(chest_type=3)
""",
    "parenchyma phenotypes": """
api.compute_parenchyma_phenotypes(ct, labels, "case")
""",
    "parenchyma phenotypes, whole lung": """
api.compute_parenchyma_phenotypes(ct, labels, "case", ["WholeLung"])
""",
    "body composition phenotypes": """
api.compute_body_composition_phenotypes(ct, labels, "case")
""",
    "intensity statistics": "api.compute_intensity_statistics(ct, labels)",
    "crop lung": "api.crop_lung(ct, labels, ['LeftLung'])",
    "distance map": "api.compute_distance_map(labels)",
}


def create_images(folder):
    """Two lungs with lobes and vessels inside a body, with noise."""
    random = np.random.default_rng(0)
    x, y, z = np.ogrid[tuple(slice(-1, 1, n * 1j) for n in SIZE)]
    labels = np.zeros(SIZE, np.uint16)
    lobes = {-0.42: ("RightSuperiorLobe", "RightMiddleLobe",
                     "RightInferiorLobe"),
             0.42: ("LeftSuperiorLobe", "LeftSuperiorLobe",
                    "LeftInferiorLobe")}
    for center, names in lobes.items():
        lung = ((x - center) / 0.33) ** 2 + (y / 0.55) ** 2 + \
            (z / 0.9) ** 2 < 1
        height = np.broadcast_to(z + 0.5 * y, SIZE)
        for name, low, high in zip(names, (0.2, -0.2, -9), (9, 0.2, -0.2)):
            labels[lung & (height >= low) & (height < high)] = \
                api.label_from(name, "UndefinedType")
    vessels = (np.sin(40 * x) + np.sin(37 * y + 5 * z) +
               np.sin(23 * z + 4 * x)) > 2.3
    labels[vessels & (labels > 0)] += api.label_from("UndefinedRegion",
                                                     "Vessel")
    body = (x / 0.95) ** 2 + (y / 0.75) ** 2 < 1
    ct = np.where(labels > 0, -860, np.where(body, 40, -1000))
    ct[labels >> 8 > 0] = 20
    ct = (ct + random.normal(0, 30, SIZE).astype(np.int16)).astype(np.int16)

    files = {}
    for name, array in (("ct", ct), ("lm", labels)):
        for prefix, part in (("", array), ("slab_", array[..., 180:220])):
            files[prefix + name] = os.path.join(folder,
                                                prefix + name + ".nrrd")
            image = api.Volume(part, SPACING).to_sitk()
            # Without compression, to measure the tools
            sitk.WriteImage(image, files[prefix + name], False)
    files["transform"] = os.path.join(folder, "transform.tfm")
    sitk.WriteTransform(sitk.TranslationTransform(3, (3.3, -2.1, 1.7)),
                        files["transform"])
    return files


def measure(command, repetitions):
    """Get the shortest time in s and the largest memory in MB."""
    times, memory = [], []
    for _ in range(repetitions):
        start = time.perf_counter()
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.PIPE)
        errors = process.stderr.read()
        _, status, usage = os.wait4(process.pid, 0)
        times.append(time.perf_counter() - start)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode:
            raise RuntimeError("%s failed: %s" % (command[0],
                                                  errors.decode()[-2000:]))
        unit = 1 if sys.platform == "darwin" else 1024
        memory.append(usage.ru_maxrss * unit / 1e6)
    return min(times), max(memory)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="CSV file where the table is written")
    parser.add_argument("--compare", help="CSV file of a previous run")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--only", default="",
                        help="Run only the cases with this text in the name")
    options = parser.parse_args()

    previous = {}
    if options.compare:
        with open(options.compare) as f:
            previous = {row["Case"]: row for row in csv.DictReader(f)}

    rows = []
    with tempfile.TemporaryDirectory(prefix="cip_benchmark_") as folder:
        # In other process, because the memory that this one has used would be
        # counted in all the cases
        with ProcessPoolExecutor(1) as executor:
            files = executor.submit(create_images, folder).result()
        files["out"] = os.path.join(folder, "out")
        cases = {"python: load only": [sys.executable, "-c", PYTHON_SETUP,
                                       files["ct"], files["lm"]]}
        for name, arguments in TOOLS.items():
            cases[name] = [name] + [a.format(**files)
                                    for a in arguments.split()]
        for name, code in PYTHON.items():
            cases["python: " + name] = [
                sys.executable, "-c", PYTHON_SETUP + code, files["ct"],
                files["lm"]]
        for name, command in cases.items():
            if options.only not in name:
                continue
            if not os.path.isabs(command[0]):
                command[0] = find_tool(command[0])
            seconds, memory = measure(command, options.repetitions)
            line = "%-45s %8.2f s %8.0f MB" % (name, seconds, memory)
            if name in previous:
                line += "   before: %8.2f s %8.0f MB" % (
                    float(previous[name]["Seconds"]),
                    float(previous[name]["Megabytes"]))
            print(line, flush=True)
            rows.append((name, round(seconds, 3), round(memory)))
    if options.out:
        with open(Path(options.out), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Case", "Seconds", "Megabytes"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
