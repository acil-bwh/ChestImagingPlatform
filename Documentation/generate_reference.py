"""Write the reference pages of docs/reference from the code.

    pip install -e '.[dev,dicom,ml,viz,itk,nipype,dcnn]'
    python Documentation/generate_reference.py
    python Documentation/generate_reference.py --check

The options of the C++ tools are read from their XML descriptions, and the ones
of the Python programs from their argument parsers. The one-line summaries are
in reference_summaries.toml. Every tool must have one, so a new tool can't be
forgotten. With --check nothing is written, and the exit code is 1 if the pages
aren't up to date.
"""
import argparse
import contextlib
import inspect
import io
import os
import re
import runpy
import sys
import tomllib
import warnings
import xml.etree.ElementTree as ElementTree
from optparse import NO_DEFAULT, OptionParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "reference"
SOURCE = "https://github.com/acil-bwh/ChestImagingPlatform/blob/develop/"
NOTE = ("<!-- Written by Documentation/generate_reference.py. "
        "Don't edit it by hand. -->\n\n")

# Page, title and introduction for each category of the XML descriptions
CPP_PAGES = {
    "Segmentation": ("cpp-segmentation", "Segmentation tools"),
    "Processing": ("cpp-processing", "Processing tools"),
    "Quantification": ("cpp-quantification", "Quantification tools"),
    "Particles": ("cpp-particles", "Particle tools"),
    "Registration": ("cpp-registration", "Registration tools"),
    "Utils": ("cpp-utilities", "Conversion and label map utilities"),
}

# Values that the XML files use when an option has no default
NO_VALUE = {"", "NA", "na", "q", "e", "N/A", "None"}


def clean(text):
    """Write a text in a single line, escaped for a Markdown table."""
    text = re.sub(r"\\+[ \t]*(\n|$)", " ", text or "")
    text = re.sub(r"\\n|\\ ", " ", text)
    text = " ".join(text.split())
    for character in "\\|<>*_[]":
        text = text.replace(character, "\\" + character)
    return text


def sentence(text):
    return text + "." if text and text[-1] not in ".:;?!" else text


def code(text):
    return "`%s`" % str(text).replace("|", "\\|")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n\n"


def built_tools():
    """Get the folders of the C++ tools that the build includes."""
    tools = []
    for folder in ("CommandLineTools", "CommandLineTools/LegacyCLIs"):
        text = (ROOT / folder / "CMakeLists.txt").read_text()
        names = re.search(r"set\s*\(\s*CLIS_DIRS([^)]*)\)", text, re.I)
        tools += [ROOT / folder / name for name in
                  re.sub(r"#.*", "", names.group(1)).split()]
    return tools


def read_cpp_tool(folder):
    root = ElementTree.parse(folder / (folder.name + ".xml")).getroot()
    options = []
    for parameter in root.iterfind("parameters/*"):
        name = parameter.findtext("name")
        if name is None:
            continue
        flags = [prefix + flag.strip().lstrip("-") for prefix, flag in
                 (("-", parameter.findtext("flag") or ""),
                  ("--", parameter.findtext("longflag") or ""))
                 if flag.strip()]
        kind = parameter.tag
        if kind == "boolean":
            kind = "flag"
        elif kind.endswith("-vector"):
            kind = "list of " + kind[:-len("-vector")]
        elif kind.endswith("-enumeration"):
            kind = kind[:-len("-enumeration")]
        if parameter.get("multiple") == "true":
            kind += ", repeatable"
        channel = (parameter.findtext("channel") or "").strip()
        if channel == "output" or parameter.tag in (
                "image", "geometry", "file", "directory", "transform"):
            kind += ", " + (channel or "input")
        description = clean(parameter.findtext("description") or
                            parameter.findtext("label"))
        choices = [e.text.strip() for e in parameter.iterfind("element")
                   if e.text]
        if choices:
            description = sentence(description) + " Values: %s." % ", ".join(map(code, choices))
        default = (parameter.findtext("default") or "").strip()
        if parameter.tag == "boolean" and default.lower() == "false":
            default = ""
        options.append((
            ", ".join(map(code, flags)) or
            "argument %s" % ((parameter.findtext("index") or "0").strip()),
            kind, description,
            "" if default in NO_VALUE else code(default)))
    category = root.findtext("category").split(".")[-1].strip()
    return category, clean(root.findtext("description")), options


def cpp_pages(summaries):
    pages = {category: [] for category in CPP_PAGES}
    names = set()
    for folder in built_tools():
        category, description, options = read_cpp_tool(folder)
        # The XML of the legacy tools has other categories
        pages[category if category in pages else "Particles"].append(
            (folder, description, options))
        names.add(folder.name)
    check_names("cpp", names, summaries)

    index = [NOTE, "# C++ command line tools\n\n",
             "The build creates %d tools. " % len(names),
             "Every tool shows its options with `--help`, and its description "
             "in XML with `--xml`, which is how 3D Slicer loads it.\n\n",
             "File names of images can have any format that ITK reads, and "
             "NRRD (`.nrrd`) is the usual one. In the options that are a "
             "list, separate the values with commas. A repeatable option is "
             "written once for each value.\n\n"]
    result = {}
    for category, (page, title) in CPP_PAGES.items():
        tools = sorted(pages[category], key=lambda tool: tool[0].name.lower())
        text = [NOTE, "# %s\n\n" % title,
                "See [all the C++ tools](cpp-tools.md).\n\n"]
        for folder, description, options in tools:
            entry = summaries[folder.name]
            text.append("## %s\n\n%s\n\n" % (folder.name, entry["summary"]))
            if entry.get("note"):
                text.append("> **Note:** %s\n\n" % entry["note"])
            if description and not entry.get("hide_description"):
                text.append("%s\n\n" % description)
            text.append(table(("Option", "Type", "Description", "Default"),
                              options))
            text.append("Source: [%s](%s)\n\n" % (
                folder.relative_to(ROOT).as_posix(),
                SOURCE.replace("/blob/", "/tree/") +
                folder.relative_to(ROOT).as_posix()))
        result[page + ".md"] = "".join(text)
        index.append("## %s\n\n" % title)
        index.append(table(("Tool", "What it does"), [
            ("[%s](%s.md#%s)" % (folder.name, page, folder.name.lower()),
             summaries[folder.name]["summary"]) for folder, _, _ in tools]))
    result["cpp-tools.md"] = "".join(index)
    return result


class ParserFound(BaseException):
    """Stops a program when it is going to read its arguments."""


def find_parser(path, as_module):
    """Run a program until it reads its arguments, and get its parser."""
    def stop(parser, *args, **kwargs):
        raise ParserFound(parser)

    methods = [(argparse.ArgumentParser, "parse_args"),
               (argparse.ArgumentParser, "parse_known_args"),
               (OptionParser, "parse_args")]
    originals = [getattr(*method) for method in methods]
    arguments, folder = sys.argv, os.getcwd()
    sys.argv = [str(path)]
    for method in methods:
        setattr(*method, stop)
    try:
        with contextlib.redirect_stdout(io.StringIO()), \
                warnings.catch_warnings():
            # The module may be loaded already by another program
            warnings.simplefilter("ignore")
            if as_module:
                module = path.relative_to(ROOT).with_suffix("")
                runpy.run_module(".".join(module.parts), run_name="__main__")
            else:
                # runpy.run_path gives another value to __package__
                exec(compile(path.read_text(), str(path), "exec"),
                     {"__name__": "__main__", "__file__": str(path),
                      "__package__": None})
    except ParserFound as found:
        return found.args[0]
    finally:
        sys.argv = arguments
        os.chdir(folder)
        for method, original in zip(methods, originals):
            setattr(*method, original)
    return None


def parser_options(parser):
    if isinstance(parser, OptionParser):
        options = list(parser.option_list)
        for group in parser.option_groups:
            options += group.option_list
        for option in options:
            if option.action in ("help", "version"):
                continue
            default = parser.defaults.get(option.dest)
            yield (option._short_opts + option._long_opts,
                   option.takes_value(), option.help, default,
                   option.choices, False)
        return
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        yield (action.option_strings or [action.dest], action.nargs != 0,
               (action.help or "").replace("(default: %(default)s)", ""),
               action.default, action.choices, action.required)


def option_rows(parser):
    rows = []
    for names, has_value, text, default, choices, required in \
            parser_options(parser):
        text = clean(re.sub(r"\[default: %default\]|%%", lambda match:
                            "%" if match.group() == "%%" else "", text or ""))
        if choices:
            text = sentence(text.strip()) + " Values: %s." % ", ".join(
                code(c) for c in choices)
        if required:
            default = "required"
        elif not has_value or default in (None, NO_DEFAULT, "", []) or \
                default == argparse.SUPPRESS:
            default = ""
        else:
            # Some programs have a file of the repository as the default
            default = code(str(default).replace("%s%s" % (ROOT, os.sep), ""))
        rows.append((", ".join(map(code, names)) +
                     ("" if has_value else " (flag)"),
                     text.strip(), default))
    return rows


def python_programs():
    """Get the Python files that can be run, in the package and in Scripts."""
    for folder in ("cip_python", "Scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            if "tests" not in path.parts and re.search(
                    r"^if\s*\(?__name__\s*==\s*.__main__.", path.read_text(), re.M):
                yield path


def python_pages(summaries, packages):
    programs = {}
    for path in python_programs():
        name = path.relative_to(ROOT).as_posix()
        programs[name] = path
    check_names("python", set(programs), summaries)

    groups = {}
    for name, path in programs.items():
        entry = summaries[name]
        if entry.get("skip"):
            continue
        parts = name.split("/")
        group = "Scripts" if parts[0] == "Scripts" else parts[1]
        groups.setdefault(group, []).append((name, path, entry))
    missing = set(groups) - set(packages)
    if missing:
        sys.exit("Packages without title in the summaries: %s" %
                 ", ".join(sorted(missing)))

    count = sum(len(group) for group in groups.values())
    index = [NOTE, "# Python programs\n\n",
             "These %d programs are modules of `cip_python` or files of the "
             "`Scripts` folder. Every one shows its options with `--help`."
             "\n\n" % count]
    result = {}
    for group, title in packages.items():
        if group not in groups:
            sys.exit("The package %s has no programs" % group)
        page = "programs-" + group.lower().replace("_", "-")
        text = [NOTE, "# %s\n\n" % title,
                "See [all the Python programs](python-tools.md).\n\n"]
        rows = []
        for name, path, entry in groups[group]:
            short = name[:-3].split("/")[-1]
            text.append("## %s\n\n%s\n\n" % (short, entry["summary"]))
            if entry.get("note"):
                text.append("> **Note:** %s\n\n" % entry["note"])
            command = "python " + name
            as_module = group != "Scripts" and not entry.get("run_as_file")
            if as_module:
                command = "python -m " + name[:-3].replace("/", ".")
            text.append("```bash\n%s %s\n```\n\n" % (
                command, entry.get("arguments", "--help")))
            if "arguments" not in entry:
                parser = find_parser(path, as_module)
                if parser is None:
                    sys.exit("%s doesn't use a parser. Describe its "
                             "arguments in the summaries." % name)
                text.append(table(("Option", "Description", "Default"),
                                  option_rows(parser)))
            text.append("Source: [%s](%s)\n\n" % (name, SOURCE + name))
            rows.append(("[%s](%s.md#%s)" % (short, page, short.lower()),
                         entry["summary"]))
        result[page + ".md"] = "".join(text)
        index += ["## %s\n\n" % title, table(("Program", "What it does"),
                                             rows)]
    result["python-tools.md"] = "".join(index)
    return result


def api_page():
    from cip_python import api

    text = [NOTE, "# Functions of cip_python.api\n\n",
            "The [guide of the Python interface](../python-api.md) explains "
            "how to use them. This page has the description of every function, "
            "class and parameter.\n\n"]
    for name in sorted(api.__all__, key=str.lower):
        value = getattr(api, name)
        if not callable(value) or not inspect.getdoc(value):
            continue
        if not getattr(value, "__module__", "").startswith("cip_python"):
            continue
        # The annotations have long names, and the text explains the types
        parameters = []
        star = False
        for parameter in inspect.signature(value).parameters.values():
            if parameter.kind is parameter.KEYWORD_ONLY and not star:
                parameters.append("*")
                star = True
            item = parameter.name
            if parameter.default is not parameter.empty:
                item += "=%r" % (parameter.default,)
            parameters.append(item)
        signature = "%s(%s)" % (name, ", ".join(parameters))
        text.append("## %s\n\n```python\n%s\n```\n\n```text\n%s\n```\n\n" % (
            name, wrap(signature), inspect.getdoc(value)))
    return {"python-api-functions.md": "".join(text)}


def wrap(signature, width=79):
    if len(signature) <= width:
        return signature
    name, arguments = signature[:-1].split("(", 1)
    lines, line = [], "   "
    # A comma inside a default value isn't the end of a parameter
    for item in re.split(r", (?![^()\[\]]*[)\]])", arguments):
        if len(line) + len(item) + 2 > width:
            lines.append(line)
            line = "   "
        line += " " + item + ","
    lines.append(line.rstrip(","))
    return "%s(\n%s)" % (name, "\n".join(lines))


def conventions_page():
    from cip_python.common import ChestConventions

    hierarchy = ChestConventions.ChestRegionsHierarchyCollection
    regions = ChestConventions.ChestRegionsCollection

    def color(values):
        return "#%02x%02x%02x" % tuple(round(255 * v) for v in values)

    text = [NOTE, "# Chest regions and types\n\n",
            "These are the values of `Resources/ChestConventions.xml`, which "
            "both the C++ and the Python code read. A voxel of a label map is "
            "`type * 256 + region`. See [label maps](../concepts.md#label-maps)"
            ".\n\n## Regions\n\n",
            table(("Value", "Name", "Part of", "Color"), [
                (str(value), code(name), ", ".join(
                    code(regions[p][1]) for p in hierarchy.get(value, [])),
                 code(color(rgb)))
                for value, (_, name, rgb) in regions.items()]),
            "## Types\n\n", table(("Value", "Name", "Color"), [
                (str(value), code(name), code(color(rgb))) for
                value, (_, name, rgb) in
                ChestConventions.ChestTypesCollection.items()]),
            "## Image features\n\n", table(("Value", "Name"), [
                (str(value), code(name)) for value, (_, name) in
                ChestConventions.ImageFeaturesCollection.items()]),
            "## Planes\n\n", table(("Value", "Name"), [
                (str(value), code(name)) for value, (_, name) in
                ChestConventions.PlanesCollection.items()])]
    return {"chest-conventions.md": "".join(text)}


def check_names(kind, names, summaries):
    missing, unknown = names - set(summaries), set(summaries) - names
    if missing or unknown:
        sys.exit("reference_summaries.toml, section %s\n  without summary: %s"
                 "\n  not in the repository: %s" % (
                     kind, ", ".join(sorted(missing)) or "-",
                     ", ".join(sorted(unknown)) or "-"))


def main():
    parser = argparse.ArgumentParser(
        description="Write the reference pages of docs/reference")
    parser.add_argument("--check", action="store_true",
                        help="Only check that the pages are up to date")
    options = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    with open(Path(__file__).with_name("reference_summaries.toml"),
              "rb") as file:
        summaries = tomllib.load(file)

    pages = {**cpp_pages(summaries["cpp"]),
             **python_pages(summaries["python"], summaries["packages"]),
             **api_page(), **conventions_page()}
    pages = {name: text.rstrip("\n") + "\n" for name, text in pages.items()}
    old = {path.name: path.read_text() for path in OUTPUT.glob("*.md")}
    changed = sorted(name for name in set(pages) | set(old)
                     if pages.get(name) != old.get(name))
    if options.check:
        if changed:
            sys.exit("Not up to date: %s\nRun python "
                     "Documentation/generate_reference.py" %
                     ", ".join(changed))
        print("The %d reference pages are up to date" % len(pages))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in changed:
        if name in pages:
            (OUTPUT / name).write_text(pages[name])
        else:
            (OUTPUT / name).unlink()
        print("Changed", name)
    print("%d pages, %d changed" % (len(pages), len(changed)))


if __name__ == "__main__":
    main()
