"""No text a user reads names the architecture of a model (since 1.4.1).

The models are named by what they classify. The works the plugin builds on
are credited in one place: core/credits.py (About, Processing help), the
Citation, License and Credits sections of the README, THIRD_PARTY_NOTICES.md
and one sentence of the store text. Everywhere else, a name of an
architecture or of an upstream work is refused here, so that a later change
cannot bring one back unnoticed.

What is checked:
- every string of the plugin's Python code (messages, labels, tooltips, help,
  log lines), docstrings and comments excepted: they are not shown. A name
  put together from constant pieces ("a" + "b", an f-string, str.format) is
  put together here too;
- the model cards and the registry fields;
- README.md, CHANGELOG.md and metadata.txt outside their credit places. In
  the README nothing is taken out before the check: what a reader sees
  outside the credit sections names no work, in a file name or a link either.

Identifiers that upgrades, downloads and the licence service depend on
(model ids, weight file names, release addresses, module paths) are not
names in a sentence: they are taken out before the check, but only where
they stand as a value (a string without a space, such as a file name, a
path or an address). An identifier inside a sentence is text, and refused.

What this test cannot see: a text made while the plugin runs (an error of
the system that quotes a file). utils/neutral.py words those, and
test_neutral_text.py and the QGIS checks cover it.
"""
import ast
import configparser
import json
import re
from pathlib import Path

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN = re.compile(r"litept|segformer|treeaibox|urbanfiltering|transformer|pointcept|ptv3"
                       r"|scatr|forestformer|oneformer|spformer|mmdet",
                       re.IGNORECASE)

# Identifiers, file names and addresses: kept as they are (see the module text).
IDENTIFIERS = re.compile(
    r"\[NRCan/TreeAIBox release v[\d.]+\]"
    r"|https://github\.com/NRCan/TreeAIBox(?:/releases/(?:download|tag)/v[\d.]+/?)?(?![\w-])"
    r"|https://github\.com/prs-eth/LitePT(?![\w/-])"
    r"|https://huggingface\.co/prs-eth/ForPT/resolve/main/02_forinstancev2_ins/"
    r"insseg-litepts-scratch-p100/model/model_last\.pth(?![\w/-])"
    r"|urbanfiltering_als_esegformer3D_112_30cm_GPU3GB(?:\.pth)?"
    r"|\bsegformer3d_urbanfiltering\b"
    r"|\blitept_l_(?:dales_10cm(?:_ema)?|mls_5cm|rail_5cm|power_20cm)(?:_fp16)?(?:\.pth|\.json)?(?![\w])"
    r"|\blitept_dependency_status\b"
    r"|core[/.]backends[/.](?:litept|segformer)(?:\.py)?(?![\w])"
    r"|core/litept/(?:LICENSE\.upstream)?(?![\w])"
    r"|core/segformer3d\.py"
)

# Whole strings that are values of the code, not text: the family of a model
# picks its backend, and the import names of the readiness check. Only in the
# modules that use them so: anywhere else such a string is refused.
CODE_VALUES = {"litept", "segformer3d", "spconv.pytorch"}
CODE_VALUE_MODULES = {
    "core/backends/__init__.py", "core/backends/litept.py", "core/backends/segformer.py",
    "core/memory.py", "core/registry.py", "gui/main_panel.py",
    "processing/classify_algorithm.py", "utils/backend_readiness.py",
    "workers/deps_install_worker.py", "tools/woodleaf_worker.py", "tools/treeseg_worker.py",
}

# The one module that holds the credits.
CREDIT_MODULES = {"core/credits.py"}

# Not text of the plugin: the vendored upstream code (its own names, under its
# own licence), the tests, and build or validation helpers that are not shipped.
SKIPPED_DIRS = {"tests", "validation", "reviews", "dist", "__pycache__"}
# forest_engine/ is the code of the forest engine as handed over: a separate
# package with its own licence and notices, which the plugin ZIP never holds
# (tests/test_forest_engine_files.py).
VENDORED = ("core/litept/", "forest_engine/")


def _strip(text):
    return IDENTIFIERS.sub(" ", text)


def _strip_values(text):
    """``text`` of the code without its identifiers, when it is a value: a
    string without a space (a file name, a path, an address, a settings
    key). A string with a space is a sentence and is checked whole."""
    return text if re.search(r"\s", text.strip()) else _strip(text)


def _docstring_nodes(tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                found.add(id(body[0].value))
    return found


def _python_files():
    for path in sorted(PLUGIN_ROOT.rglob("*.py")):
        relative = path.relative_to(PLUGIN_ROOT).as_posix()
        if relative.split("/")[0] in SKIPPED_DIRS or "__pycache__" in relative:
            continue
        if relative.startswith(VENDORED) or relative in CREDIT_MODULES:
            continue
        yield relative, path


def _folded(node):
    """The text ``node`` makes when it is put together from constants only:
    "a" + "b", an f-string, "{}{}".format("a", "b"), "".join([...]). None
    when a part is not a constant (the constants are then checked one by one)."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _folded(node.left), _folded(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr):
        parts = [_folded(value) for value in node.values]
        return None if any(part is None for part in parts) else "".join(parts)
    if isinstance(node, ast.FormattedValue):
        return _folded(node.value) if node.format_spec is None and node.conversion == -1 else None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and not node.keywords):
        target = _folded(node.func.value)
        if target is None:
            return None
        if node.func.attr == "format":
            values = [_folded(arg) for arg in node.args]
            if any(value is None for value in values):
                return None
            try:
                return target.format(*values)
            except (IndexError, KeyError, ValueError):
                return None
        if (node.func.attr == "join" and len(node.args) == 1
                and isinstance(node.args[0], (ast.List, ast.Tuple))):
            values = [_folded(item) for item in node.args[0].elts]
            return None if any(value is None for value in values) else target.join(values)
    return None


def _shown_strings(path):
    """(line, text) of every string constant of ``path`` that is not a
    docstring, and of every text put together from constants (``_folded``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings):
            yield node.lineno, node.value
        elif isinstance(node, (ast.BinOp, ast.JoinedStr, ast.Call)):
            text = _folded(node)
            if text is not None:
                yield node.lineno, text


def _names_in_code(relative, path):
    for line, text in _shown_strings(path):
        if text in CODE_VALUES and relative in CODE_VALUE_MODULES:
            continue
        if FORBIDDEN.search(_strip_values(text)):
            yield f"{relative}:{line}: {text[:100]!r}"


def test_no_string_of_the_code_names_an_architecture():
    problems = []
    for relative, path in _python_files():
        problems += list(_names_in_code(relative, path))
    assert not problems, "architecture names in strings of the code:\n" + "\n".join(problems)


def test_every_python_file_of_the_zip_is_checked():
    """No folder of the upload ZIP is left out of the check of the code."""
    checked = {relative for relative, _path in _python_files()}
    for path in _shipped_files():
        relative = path.relative_to(PLUGIN_ROOT).as_posix()
        if path.suffix != ".py" or relative.startswith(VENDORED) or relative in CREDIT_MODULES:
            continue
        assert relative in checked, relative


@pytest.mark.parametrize("source", [
    'message = "LitePT is here"',
    'message = f"LitePT {1}"',
    'message = "Lite" "PT"',
    'message = "Lite" + "PT"',
    "message = f\"Lite{'PT'}\"",
    'message = "{}{}".format("Lite", "PT")',
    'message = "".join(["Lite", "PT"])',
    'message = "Running litept_l_rail_5cm weights"',
    'message = "Moved litept_l_mls_5cm_fp16.pth into its folder"',
    'message = "litept"',
    'message = "The PTv3 model"',
])
def test_the_check_of_the_code_sees_these(source, tmp_path):
    """Names a reviewer slipped in and the first gate let through: put
    together from pieces, an identifier inside a sentence, a code value in a
    module that has no use for it."""
    path = tmp_path / "probe.py"
    path.write_text(source + "\n", encoding="utf-8")
    assert list(_names_in_code("utils/probe.py", path)), source


@pytest.mark.parametrize("source", [
    'folder = "models/litept_l_rail_5cm"',
    'name = "litept_l_dales_10cm_ema_fp16.pth"',
    'key = "output_codes/litept_l_power_20cm"',
    'message = "Running the Railway model"',
])
def test_the_check_of_the_code_leaves_values_alone(source, tmp_path):
    path = tmp_path / "probe.py"
    path.write_text(source + "\n", encoding="utf-8")
    assert not list(_names_in_code("utils/probe.py", path)), source


def test_the_check_itself_sees_a_name():
    """The filter must not hide a real name next to an identifier."""
    assert FORBIDDEN.search(_strip("LitePT-L Railway runs on litept_l_rail_5cm_fp16.pth"))
    assert FORBIDDEN.search(_strip("the SegFormer 3D engine"))
    assert FORBIDDEN.search(_strip("a point transformer"))
    assert not FORBIDDEN.search(_strip("output_codes/litept_l_power_20cm"))
    assert not FORBIDDEN.search(_strip(
        "https://github.com/NRCan/TreeAIBox/releases/download/v1.0/"
        "urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth"))


def test_the_identifier_filter_hides_only_known_identifiers():
    for text in ("The litept_l_airborne model is a litept_l_transformer",
                 "https://github.com/prs-eth/LitePT-L-point-transformer",
                 "core/litept/the_LitePT_transformer_model",
                 "https://github.com/NRCan/TreeAIBox-SegFormer",
                 "litept_l_rail_5cm_transformer"):
        assert FORBIDDEN.search(_strip(text)), text
    for text in ("models/litept_l_rail_5cm", "litept_l_dales_10cm_ema_fp16.pth",
                 "core/litept/LICENSE.upstream", "core/segformer3d.py", "core/backends/litept.py",
                 "https://github.com/prs-eth/LitePT", "https://github.com/NRCan/TreeAIBox",
                 "[NRCan/TreeAIBox release v1.0](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0)"):
        assert not FORBIDDEN.search(_strip(text)), text


# Values of the model cards that the code reads and no window shows. Only in
# the cards (the JSON files next to the registry): in any other JSON file
# every value is checked.
JSON_CODE_KEYS = {"id", "family", "weights_file", "type"}


def _is_model_card(relative):
    return relative.startswith("core/") and relative.count("/") == 1 and relative.endswith(".json")


def _json_strings(value, key="", card=True):
    if isinstance(value, dict):
        for name, item in value.items():
            if card and name == "architecture":
                continue        # hyperparameters of the network: read by the backend only
            yield from _json_strings(item, name, card)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item, key, card)
    elif isinstance(value, str) and not (card and key in JSON_CODE_KEYS):
        yield key, value


def _shipped_files():
    """The files of the upload ZIP, as build_zip.py collects them."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("alc_build_zip", PLUGIN_ROOT / "build_zip.py")
    build_zip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_zip)
    return [path for path in build_zip.collect()]


def test_shipped_files_that_are_not_code_name_no_architecture():
    """Model cards, icons and the other text files of the ZIP (the four documents
    with credit places have their own tests below)."""
    documents = {"README.md", "CHANGELOG.md", "metadata.txt", "THIRD_PARTY_NOTICES.md"}
    checked, problems = 0, []
    for path in _shipped_files():
        relative = path.relative_to(PLUGIN_ROOT).as_posix()
        if (path.suffix in (".py", ".png") or relative in documents
                or relative.startswith(VENDORED)):
            continue
        checked += 1
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            card = json.loads(text)
            for key, value in _json_strings(card, card=_is_model_card(relative)):
                if FORBIDDEN.search(_strip_values(value)):
                    problems.append(f"{relative}: {key}: {value[:80]!r}")
            if relative.startswith("core/litept_l_"):
                assert card["display_name"] and "LitePT" not in card["display_name"], relative
        else:
            problems += [f"{relative}: {line}" for line in _named_lines(text)]
    assert checked >= 16, checked       # five JSON files, nine icons, the two licences, i18n notes
    assert not problems, "\n".join(problems)


def test_credits_name_the_works_and_their_authors():
    from _load import load_plugin_module
    credits = load_plugin_module("core.credits")
    titles = [title for title, _credit, _url in credits.CREDITS]
    assert titles == ["LitePT", "TreeAIBox, UrbanFiltering 3D SegFormer", "SCATR-ITS",
                      "ForestFormer3D", "ForPT"]
    text = credits.credits_html()
    for part in ("Yuanwen Yue", "Damien Robert", "Jianyuan Wang", "Sunghwan Hong",
                 "Jan Dirk Wegner", "Christian Rupprecht", "Konrad Schindler", "CVPR 2026",
                 "ETH Zurich", "MIT licence", "https://github.com/prs-eth/LitePT",
                 "Zhouxin Xi", "Charumitha Selvaraj", "Natural Resources Canada",
                 "Crown Copyright", "CC BY-NC 4.0", "https://github.com/NRCan/TreeAIBox",
                 "Lassi Ruoppa", "Verneri Seppänen", "Antero Kukko", "Juha Hyyppä",
                 "arXiv:2611.26715", "https://doi.org/10.48550/arXiv.2611.26715",
                 "non-commercial use", "Binbin Xiang", "Rasmus Astrup", "ICCV 2025",
                 "https://github.com/SmartForest-no/ForestFormer3D",
                 "arXiv:2609.24787", "https://github.com/prs-eth/ForPT", "FOR-instanceV2"):
        assert part in text, part
    # The credits name works, and no classifier of the plugin.
    for word in ("Airborne", "Mobile mapping", "Railway", "Power lines", "engine",
                 "Forest inventory"):
        assert word not in text, word


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

def _sections(markdown, level):
    """{heading: text} of the ``level`` headings ('## ') of a Markdown text;
    the text before the first heading is under ''."""
    sections, heading, lines = {}, "", []
    fence = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith(level) and not line.startswith(level + "#"):
            sections[heading] = "\n".join(lines)
            heading, lines = line[len(level):].strip(), []
        else:
            lines.append(line)
    sections[heading] = "\n".join(lines)
    return sections


def _named_lines(text):
    return [line.strip()[:110] for line in text.splitlines() if FORBIDDEN.search(_strip(line))]


def _raw_named_lines(text):
    """The lines that name a work, with nothing taken out first: a file name,
    the label of a link and its address count as much as a sentence."""
    return [line.strip()[:110] for line in text.splitlines() if FORBIDDEN.search(line)]


def test_readme_names_the_works_only_in_its_credit_sections():
    readme = (PLUGIN_ROOT / "README.md").read_text(encoding="utf-8")
    sections = _sections(readme, "## ")
    credit_sections = {"Citation", "License", "Credits"}
    assert credit_sections <= set(sections), sorted(sections)
    problems = []
    for heading, text in sections.items():
        if heading in credit_sections:
            continue
        # The heading itself is read too, and nothing is taken out: the
        # README is what a visitor of the repository sees first.
        problems += [f"## {heading}: {line}" for line in _raw_named_lines(heading + "\n" + text)]
    assert not problems, "\n".join(problems)
    # The credits are there, complete.
    assert "yuelitept2026" in sections["Citation"]
    assert "Xi, Zhouxin" in sections["Citation"]
    for part in ("ETH Zurich", "Zhouxin Xi", "Charumitha Selvaraj", "Abderrazzaq Kharroubi"):
        assert part in sections["Credits"], part
    assert "core/litept/" in sections["License"] and "core/segformer3d.py" in sections["License"]
    # The release of the standard engine's weights is linked from the credits.
    assert "https://github.com/NRCan/TreeAIBox/releases/tag/v1.0" in sections["Credits"]


def test_the_check_of_the_readme_sees_a_file_name_a_link_and_a_heading():
    for text in ("| File | `urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth` |",
                 "[NRCan/TreeAIBox release v1.0](https://example.org/release)",
                 "[the release](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0)",
                 "The PTv3 heading"):
        assert _raw_named_lines(text), text
    sections = _sections("intro\n## LitePT notes\ntext\n## Credits\nLitePT\n", "## ")
    assert _raw_named_lines("LitePT notes" + "\n" + sections["LitePT notes"])


def test_changelog_names_the_works_only_in_credit_lines():
    changelog = (PLUGIN_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    sections = _sections(changelog, "## ")
    problems = []
    for heading, text in sections.items():
        lines = _named_lines(text)
        if heading.startswith("[1.0.0]"):
            # The credit of the first release, which had one model: its Credits part only.
            credit = _sections(text, "### ").get("Credits", "")
            lines = [line for line in lines if line not in _named_lines(credit)]
        problems += [f"## {heading}: {line}" for line in lines]
    assert not problems, "\n".join(problems)


def test_store_text_names_the_works_in_one_credit_sentence():
    parser = configparser.ConfigParser()
    parser.read(PLUGIN_ROOT / "metadata.txt", encoding="utf-8")
    general = parser["general"]
    for key in ("name", "description", "tags", "changelog"):
        lines = _named_lines(general.get(key, ""))
        assert not lines, (key, lines)
    about = " ".join(general.get("about", "").split())
    credit = ("Builds on LitePT and ForPT (ETH Zurich) and TreeAIBox (Natural Resources "
              "Canada); see About and the README credits.")
    assert about.count(credit) == 1, about
    assert not FORBIDDEN.search(_strip(about.replace(credit, " "))), about


def test_notices_name_the_works_in_their_own_sections_only():
    notices = (PLUGIN_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    sections = _sections(notices, "## ")
    credit_sections = {"LitePT", "TreeAIBox, UrbanFiltering 3D SegFormer",
                       "Forest engine (Forest inventory tool, since 1.5.0)",
                       "Wood and leaf model (Wood and leaf separation tool, since 1.5.0)"}
    assert credit_sections <= set(sections), sorted(sections)
    forest = sections["Forest engine (Forest inventory tool, since 1.5.0)"]
    for part in ("not included in this plugin", "non-commercial use", "Lassi Ruoppa",
                 "arXiv:2611.26715", "MIT licence", "Attribution-NonCommercial 4.0",
                 "commit b58cd52", "ported on 8 December 2026", "ForestFormer3D",
                 "torch-graph-components", "Damien Robert", "Apache License", "SPFormer",
                 "core/forest_config.py", "10.5281/zenodo.3698956", "10.5281/zenodo.8287792"):
        assert part in forest, part
    problems = []
    for heading, text in sections.items():
        if heading not in credit_sections:
            problems += [f"## {heading}: {line}" for line in _named_lines(text)]
    assert not problems, "\n".join(problems)
    # The weights notices name the models by what they classify.
    weights = sections["Model weights"]
    for heading in ("### Airborne (NVIDIA GPU engine)", "### Mobile mapping", "### Railway",
                    "### Power lines"):
        assert heading in weights, heading
    assert weights.count("© 2026 Abderrazzaq Kharroubi") == 4
    # The adapted code has its notice, and the permission says what it covers.
    treeaibox = sections["TreeAIBox, UrbanFiltering 3D SegFormer"]
    for part in ("core/segformer3d.py", "core/classifier_core.py", "adapted (modified)",
                 "CC BY-NC 4.0", "Crown Copyright", "Zhouxin Xi", "Charumitha Selvaraj",
                 "permitted the use of the UrbanFiltering 3D SegFormer in this plugin"):
        assert part in treeaibox, part


def test_members_licence_names_no_work():
    text = (PLUGIN_ROOT / "MEMBERS_MODELS_LICENCE.md").read_text(encoding="utf-8")
    assert not _named_lines(text), _named_lines(text)


def test_adapted_code_carries_its_notice():
    for name in ("core/segformer3d.py", "core/classifier_core.py"):
        head = (PLUGIN_ROOT / name).read_text(encoding="utf-8")[:700]
        for part in ("TreeAIBox", "Zhouxin Xi", "Crown Copyright", "CC BY-NC 4.0",
                     "THIRD_PARTY_NOTICES.md"):
            assert part in head, (name, part)
    assert (PLUGIN_ROOT / "core/litept/LICENSE.upstream").is_file()


def test_download_log_names_the_source_without_the_file():
    """The log of a download says where the file comes from by host and release:
    the address of a weights file (its name included) is not logged."""
    source = (PLUGIN_ROOT / "utils" / "model_manager.py").read_text(encoding="utf-8")
    label = _neutral_module()["source_label"]
    release = "https://github.com/akharroubi/AerialLidarClassifier/releases/download"
    assert label(f"{release}/v1.2/litept_l_mls_5cm_fp16.pth") == "github.com (release v1.2)"
    assert label("https://github.com/NRCan/TreeAIBox/releases/download/v1.0/"
                 "urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth") == "github.com (release v1.0)"
    assert label("https://relay.example/v1/models/m?token=abc.def") == "relay.example"
    assert label("not an address") == "the download address"
    # An address that cannot be read as one only changes the wording: the
    # download is still tried (1.4.1 before its review raised here, and the
    # other addresses were never tried).
    for url in ("http://[bad", "http://[::1", "", None, "https://"):
        assert label(url) == "the download address", url
    for url in (f"{release}/v1.1/litept_l_dales_10cm_ema_fp16.pth",
                "https://github.com/NRCan/TreeAIBox/releases/download/v1.0/x_esegformer3D.pth",
                "https://relay.example/v1/models/litept_l_rail_5cm?token=abc"):
        shown = label(url)
        assert not FORBIDDEN.search(shown) and "token" not in shown and ".pth" not in shown, shown
    # The three places that say where a file came from use the label, or fixed words.
    assert source.count("_source_label(current_url)") == 2
    assert "current_url.split(" not in source
    assert '_verify_and_promote(tmp_path, "the imported file")' in source
    assert '_verify_and_promote(tmp_path, "the licence service")' in source
    # No message names a weights file or a model folder by its id.
    for line, text in _shown_strings(PLUGIN_ROOT / "utils" / "model_manager.py"):
        assert "models/{" not in text, (line, text)
    assert "{self.spec.weights_filename}" not in source
    assert "{self.spec.id} folder" not in source
    # Nor a path of the model's folder, nor the text of a system error (it
    # quotes the path): the reason of the system is said, without the file.
    for part in ("{self.model_dir()}", "{final_path.parent}", "{legacy.name}", "{exc}",
                 "str(url).split("):
        assert part not in source, part


@pytest.mark.parametrize("name", ["README.md", "CHANGELOG.md", "metadata.txt",
                                  "THIRD_PARTY_NOTICES.md"])
def test_documents_show_no_parameter_count(name):
    text = (PLUGIN_ROOT / name).read_text(encoding="utf-8")
    assert not re.search(r"\b\d+(?:\.\d+)?\s*M parameters", text), name


# ---------------------------------------------------------------------------
# Texts made while the plugin runs (utils/neutral.py)
# ---------------------------------------------------------------------------

def _neutral_module():
    """utils/neutral.py run on its own (it needs neither QGIS nor the plugin
    package), with the models of the real registry."""
    from _load import load_plugin_module
    registry = load_plugin_module("core.registry")
    namespace = {"__name__": "alc_neutral"}
    source = (PLUGIN_ROOT / "utils" / "neutral.py").read_text(encoding="utf-8")
    exec(compile(source, "utils/neutral.py", "exec"), namespace)  # nosec B102
    rows = []
    for spec in registry.MODELS:
        folders = tuple(str(url).rsplit("/", 1)[0].lower() for url in spec.weights_urls or ())
        rows.append((str(spec.weights_filename), str(spec.id), str(spec.short_name), folders))
    rows.sort(key=lambda row: -len(row[0]))
    namespace["_known"] = lambda: rows
    namespace["MODELS"] = registry.MODELS
    return namespace


def test_an_error_of_the_system_or_the_network_names_the_model_not_its_file():
    neutral = _neutral_module()
    word = neutral["neutral_text"]
    models = neutral["MODELS"]
    release = "https://github.com/akharroubi/AerialLidarClassifier/releases/download"
    folder = "C:\\Users\\A User\\AppData\\Roaming\\QGIS\\QGIS3\\profiles\\default\\AerialLidarClassifier\\models"
    for spec in models:
        path = f"{folder}\\{spec.id}\\{spec.weights_filename}"
        texts = [
            f"[Errno 13] Permission denied: {path!r}",
            f"[Errno 2] No such file or directory: '{path}'",
            f"[WinError 32] The process cannot access the file: \"{path}\"",
            f"Cannot open /home/user/.local/share/QGIS/QGIS3/models/{spec.id}/{spec.weights_filename}",
            f"Moved {spec.weights_filename} into models/{spec.id}/",
            f"[Errno 28] No space left on device: '{folder}\\{spec.id}\\weights-abc.part'",
            f"Error transferring http://127.0.0.1:5123/{spec.weights_filename} - server replied: Not Found",
            f"Unexpected error downloading {release}/v1.2/{spec.weights_filename}: timeout",
            f"https://relay.example/v1/models/{spec.id}?token=abc.def refused",
            f"model {spec.id} failed",
        ] + [f"Error transferring {url} - server replied: Not Found" for url in spec.weights_urls]
        for text in texts:
            shown = word(text)
            assert not FORBIDDEN.search(shown), (text, shown)
            assert spec.id not in shown and spec.weights_filename not in shown, (text, shown)
            assert "token" not in shown, shown
            assert spec.short_name in shown or "127.0.0.1" in shown or "github.com" in shown \
                or "relay.example" in shown, (text, shown)
        # A path that is not quoted, with a space in a folder: the whole path goes.
        assert word(f"Cannot open {folder}\\{spec.id}\\{spec.weights_filename}") == \
            f"Cannot open the weights file of the {spec.short_name}"
        # Two paths in one line: the one that names no model stays whole.
        assert word(f"Failed on C:\\data\\a b.las: cannot open {folder}\\{spec.id}\\{spec.weights_filename}") \
            == f"Failed on C:\\data\\a b.las: cannot open the weights file of the {spec.short_name}"
        # The configuration file named after the id is not taken for a folder.
        shown = word(f"No such file or directory: 'C:\\plugins\\core\\{spec.id}.json'")
        assert "folder of" not in shown and spec.id not in shown, shown
        assert not FORBIDDEN.search(shown), shown
    # The reason of the system stays, and so does everything that names no model.
    assert "Permission denied" in word(f"[Errno 13] Permission denied: '{folder}\\x\\{models[0].weights_filename}'")
    for text in ("Failed on survey 12.laz: out of memory",
                 "See https://github.com/akharroubi/AerialLidarClassifier/issues",
                 'File "C:\\plugins\\Aerial_LiDAR_Classifier\\core\\backends\\litept.py", line 254, in load',
                 "Classification finished: 3 files in C:\\data\\out", ""):
        assert word(text) == text, text
    # Never raises, whatever it is given.
    assert word(None) == "None"
    assert word(b"bytes") == "b'bytes'"


def test_the_reason_of_a_system_error_is_said_without_its_file():
    neutral = _neutral_module()
    reason = neutral["os_reason"]
    spec = neutral["MODELS"][0]
    path = f"C:\\models\\{spec.id}\\{spec.weights_filename}"
    assert reason(PermissionError(13, "Permission denied", path)) == "Permission denied"
    assert reason(OSError(28, "No space left on device")) == "No space left on device"
    said = reason(OSError(f"cannot write {path}"))
    assert spec.id not in said and spec.weights_filename not in said and said
    assert reason(OSError()) == "OSError"


def test_every_message_of_the_plugin_log_is_worded_on_its_way():
    """The four log functions pass their text through neutral_text, and so do
    the panel (a failed run) and Processing (its error)."""
    logger = (PLUGIN_ROOT / "utils" / "logger.py").read_text(encoding="utf-8")
    tree = ast.parse(logger)
    for name in ("log_info", "log_warning", "log_error", "log_success"):
        function = next(node for node in ast.walk(tree)
                        if isinstance(node, ast.FunctionDef) and node.name == name)
        first = ast.unparse(function.body[0])
        assert first == "message = neutral_text(message)", (name, first)
        assert "str(message)" not in ast.unparse(function), name
    panel = (PLUGIN_ROOT / "gui" / "main_panel.py").read_text(encoding="utf-8")
    assert "failure = neutral_text(self.task.error_message)" in panel
    assert "{self.task.error_message" not in panel
    processing = (PLUGIN_ROOT / "processing" / "classify_algorithm.py").read_text(encoding="utf-8")
    assert "worded = neutral_text(said)" in processing


def test_the_weights_guard_names_the_model_when_its_file_cannot_be_opened():
    """A weights file that went away, or that the system refuses to open,
    after the run was prepared: the error names the model and the reason."""
    source = (PLUGIN_ROOT / "utils" / "weights.py").read_text(encoding="utf-8")
    assert "class WeightsUnreadable(OSError)" in source
    assert source.count("raise WeightsUnreadable(") == 2
    assert source.count(") from None") >= 2
    assert 'with open(path, "rb") as stream' not in source
    backend = (PLUGIN_ROOT / "core" / "backends" / "litept.py").read_text(encoding="utf-8")
    assert "weights_path.name" not in backend
    assert "has no CPU" not in backend and "no CPU or" not in backend
