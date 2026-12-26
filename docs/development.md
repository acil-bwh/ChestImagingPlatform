# Development

## Repository layout

| Folder | Contents |
| --- | --- |
| `CommandLineTools` | One folder for each C++ tool, with its code, description and test |
| `Common`, `IO`, `Utilities` | [C++ libraries](cpp-libraries.md) |
| `InteractiveTools` | [Programs with windows](cpp-libraries.md#interactive-tools) |
| `cip_python` | [Python packages](python-packages.md). The tests of each package are in its `tests` folder |
| `Scripts` | Programs that run a whole pipeline: vessels, airways and registration |
| `Resources` | Chest conventions, lobe atlas, training data for emphysema, colors and schemas |
| `Testing/Data` | Small images and expected results for the tests |
| `tests` | Tests of the C++ tools, of `cip_python.api` and of the agreement between them, and the results before the modernization |
| `benchmarks` | Time and memory of the slowest steps |
| `CMake` | Modules of the build |
| `Documentation` | Script that writes the reference pages, and the Doxygen configuration |
| `docs` | This documentation |

`pyproject.toml` is the only file with the Python version, the packages and the settings of the Python tools. `CMakePresets.json` has the configurations of the C++ build, and `environment-build.yml` the conda packages that it needs.

## Prepare the environment

Build the C++ tools as in [Installation](installation.md), and install the Python package with the extras for development:

```bash
python3 -m venv .venv-dev
source .venv-dev/bin/activate
pip install -e '.[dev,dicom,ml,viz,itk,nipype]'
export CIP_PATH=$PWD/build/conda-release/bin   # macos-release on a Mac
export TEEM_PATH=$PWD/build/conda-release/_deps/Teem-build/bin
```

## Tests

```bash
ctest --preset conda-release -LE python     # C++ tools and libraries
ruff check cip_python Scripts tests benchmarks Documentation
pytest                                      # Python
```

- On a Mac, use `macos-release` instead of `conda-release`.
- Run one C++ test with `ctest --preset conda-release -R <name>`, and one Python file with `pytest <file>`.
- The Python tests that need a tool or an extra that is not installed are skipped, with the reason.
- `ctest` can run the Python tests too. Configure with `-DCIP_PYTEST_PYTHON=$PWD/.venv-dev/bin/python`, and then use `ctest --preset conda-release -L python`.
- `tests/tools` runs the C++ tools with small images, and `tests/parity` compares the Python functions with them, so both need the build.
- `tests/baseline` has the results before the modernization of 2026, to know if a failure is new.

**Memory errors.** The preset `linux-asan` builds the tools with checks that stop at memory errors and undefined behavior:

```bash
cmake --preset linux-asan
cmake --build --preset linux-asan
ctest --preset linux-asan -LE large
```

**Coverage.** `pytest --cov=cip_python --cov-report=term-missing` shows the lines of Python that no test runs.

**Large images.** Some tests need complete CT scans, which are not in the repository. `Testing/Data/Large/README.md` explains how to run them.

**On GitHub.** `.github/workflows/tests.yml` builds the tools and runs the tests on Ubuntu 24.04 and 26.04 and on macOS with Apple Silicon, with Python 3.12 to 3.14 and with the ITK and VTK of conda-forge and of Ubuntu. `docs.yml` builds this documentation.

**Add a C++ test.** Write it in the `CMakeLists.txt` of the tool with `CIP_ADD_TEST`, as in `CommandLineTools/ExampleCLI`. The input files are in `Testing/Data/Input`, and the expected results in the folder `Data/Baseline` of the tool.

**Add a Python test.** Create a file `test_<name>.py` in the `tests` folder of the package.

**Performance.** `benchmarks/run_benchmarks.py` measures the slowest steps. See `benchmarks/README.md`.

## Chest conventions

To add or change a region, a type or a color, edit only `Resources/ChestConventions.xml`. The C++ header is written during the build, and Python reads the file directly. Never change the value of an existing name, because the label maps that people already have would change their meaning.

## Generated files

Some files come from others. Update them when you change a tool or its options:

| File | Command |
| --- | --- |
| `docs/reference/*.md` | `python Documentation/generate_reference.py` |
| `cip_python/nipype/interfaces/cip/cip.py` | `python cip_python/nipype/interfaces/cip/generate_classes.py`, with the C++ tools built |

## Documentation

The guides are Markdown files in `docs`, and you can read them on GitHub. The pages in `docs/reference` are written by `Documentation/generate_reference.py` from the descriptions of the tools, so don't edit them by hand.

When you add a tool, a program or a function:

1. Write a short summary of it in `Documentation/reference_summaries.toml`. The script stops if one is missing.
2. Run the script, with the extras `dicom,ml,viz,itk,nipype,dcnn` installed.
3. Mention it in [Workflows](workflows.md), and in [Python packages](python-packages.md) if it is a module.

To check that the reference is up to date, and to see the documentation as a site:

```bash
python Documentation/generate_reference.py --check
pip install zensical
zensical serve
```

`mkdocs.yml` has the configuration of the site.

## Commits

Start the message of each commit with one of these codes:

| Code | Use |
| --- | --- |
| `ENH` | Improvement of the code |
| `DEB` | Bug fix |
| `COMP` | Change needed to compile or link |
| `STYLE` | Change of style, without effect on the results |
| `ADD` | New file or folder |
| `DOC` | Documentation |

If a change modifies the results of a tool, say so in the message, with the reason.

## Coding style

**C++:** follow the ITK coding style, in the [ITK Software Guide](https://itk.org/ItkSoftwareGuide.pdf). Also:

- Avoid white space immediately inside brackets, braces and parentheses, and before a comma, semicolon or colon.
- Use one space before and after `+`, `-`, `<<`, `>>`, `&&`, `||`, `+=`, `*=`, `-=`, `/=`, `==`, `<`, `>` and `=`, and none for `*` and `/`.
- Use `//` for each line of a comment, followed by a space and a capital letter if it begins a sentence.
- Write the comments of the classes and functions in Doxygen style.

**Python:** follow [PEP 8](https://peps.python.org/pep-0008/), with lines of up to 120 characters. Don't use spaces around the `=` of keyword arguments and default values. To run other programs, use `cip_python.utils.tool_runner.run_tool`, never a shell.

## Report a problem

Open an [issue on GitHub](https://github.com/acil-bwh/ChestImagingPlatform/issues) or write to chestimagingplatform-users@googlegroups.com. Never send images or files with personal data of patients.
