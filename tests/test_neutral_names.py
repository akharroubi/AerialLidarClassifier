"""No text a user reads names the architecture of a model (since 1.4.1).

The models are named by what they classify. The works the plugin builds on
are credited in one place: core/credits.py (About, Processing help), the
Citation, License and Credits sections of the README, THIRD_PARTY_NOTICES.md
and one sentence of the store text. Everywhere else, a name of an
architecture or of an upstream work is refused here, so that a later change
cannot bring one back unnoticed.

What is checked:
- every string of the plugin's Python code (messages, labels, tooltips, help,
  log lines), docstrings and comments excepted: they are not shown;
- the model cards and the registry fields;
- README.md, CHANGELOG.md and metadata.txt outside their credit places.

Identifiers that upgrades, downloads and the licence service depend on
(model ids, weight file names, release addresses, module paths) are not
names in a sentence: they are taken out before the check.
"""
import ast
import configparser
import json
import re
from pathlib import Path

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN = re.compile(r"litept|segformer|treeaibox|urbanfiltering|transformer|pointcept",
                       re.IGNORECASE)

# Identifiers, file names and addresses: kept as they are (see the module text).
IDENTIFIERS = re.compile(
    r"\[NRCan/TreeAIBox release v[\d.]+\]"
    r"|https://github\.com/NRCan/TreeAIBox(?:/releases/(?:download|tag)/v[\d.]+/?)?(?![\w-])"
    r"|https://github\.com/prs-eth/LitePT(?![\w/-])"
    r"|urbanfiltering_als_esegformer3D_112_30cm_GPU3GB(?:\.pth)?"
    r"|\bsegformer3d_urbanfiltering\b"
    r"|\blitept_l_(?:dales_10cm(?:_ema)?|mls_5cm|rail_5cm|power_20cm)(?:_fp16)?(?:\.pth|\.json)?(?![\w])"
    r"|\blitept_dependency_status\b"
    r"|core[/.]backends[/.](?:litept|segformer)(?:\.py)?(?![\w])"
    r"|core/litept/(?:LICENSE\.upstream)?(?![\w])"
    r"|core/segformer3d\.py"
)

# Whole strings that are values of the code, not text: the family of a model
# picks its backend, and the import names of the readiness check.
CODE_VALUES = {"litept", "segformer3d", "spconv.pytorch"}

# The one module that holds the credits.
CREDIT_MODULES = {"core/credits.py"}

# Not text of the plugin: the vendored upstream code (its own names, under its
# own licence), the tests, and build or validation helpers that are not shipped.
SKIPPED_DIRS = {"tests", "validation", "reviews", "dist", "__pycache__", "i18n", "assets"}
VENDORED = ("core/litept/",)


def _strip(text):
    return IDENTIFIERS.sub(" ", text)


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


def _shown_strings(path):
    """(line, text) of every string constant of ``path`` that is not a docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings):
            yield node.lineno, node.value


def test_no_string_of_the_code_names_an_architecture():
    problems = []
    for relative, path in _python_files():
        for line, text in _shown_strings(path):
            if text in CODE_VALUES:
                continue
            if FORBIDDEN.search(_strip(text)):
                problems.append(f"{relative}:{line}: {text[:100]!r}")
    assert not problems, "architecture names in strings of the code:\n" + "\n".join(problems)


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


# Values of the shipped JSON files that the code reads and no window shows.
JSON_CODE_KEYS = {"id", "family", "weights_file", "type"}


def _json_strings(value, key=""):
    if isinstance(value, dict):
        for name, item in value.items():
            if name == "architecture":
                continue        # hyperparameters of the network: read by the backend only
            yield from _json_strings(item, name)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item, key)
    elif isinstance(value, str) and key not in JSON_CODE_KEYS:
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
            for key, value in _json_strings(card):
                if FORBIDDEN.search(_strip(value)):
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
    assert titles == ["LitePT", "TreeAIBox, UrbanFiltering 3D SegFormer"]
    text = credits.credits_html()
    for part in ("Yuanwen Yue", "Damien Robert", "Jianyuan Wang", "Sunghwan Hong",
                 "Jan Dirk Wegner", "Christian Rupprecht", "Konrad Schindler", "CVPR 2026",
                 "ETH Zurich", "MIT licence", "https://github.com/prs-eth/LitePT",
                 "Zhouxin Xi", "Charumitha Selvaraj", "Natural Resources Canada",
                 "Crown Copyright", "CC BY-NC 4.0", "https://github.com/NRCan/TreeAIBox"):
        assert part in text, part
    # The credits name works, and no classifier of the plugin.
    for word in ("Airborne", "Mobile mapping", "Railway", "Power lines", "engine"):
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


def test_readme_names_the_works_only_in_its_credit_sections():
    readme = (PLUGIN_ROOT / "README.md").read_text(encoding="utf-8")
    sections = _sections(readme, "## ")
    credit_sections = {"Citation", "License", "Credits"}
    assert credit_sections <= set(sections), sorted(sections)
    problems = []
    for heading, text in sections.items():
        if heading in credit_sections:
            continue
        problems += [f"## {heading}: {line}" for line in _named_lines(text)]
    assert not problems, "\n".join(problems)
    # The credits are there, complete.
    assert "yuelitept2026" in sections["Citation"]
    assert "Xi, Zhouxin" in sections["Citation"]
    for part in ("ETH Zurich", "Zhouxin Xi", "Charumitha Selvaraj", "Abderrazzaq Kharroubi"):
        assert part in sections["Credits"], part
    assert "core/litept/" in sections["License"] and "core/segformer3d.py" in sections["License"]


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
    credit = ("Builds on LitePT (ETH Zurich) and TreeAIBox (Natural Resources Canada); "
              "see About and the README credits.")
    assert about.count(credit) == 1, about
    assert not FORBIDDEN.search(_strip(about.replace(credit, " "))), about


def test_notices_name_the_works_in_their_own_sections_only():
    notices = (PLUGIN_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    sections = _sections(notices, "## ")
    credit_sections = {"LitePT", "TreeAIBox, UrbanFiltering 3D SegFormer"}
    assert credit_sections <= set(sections), sorted(sections)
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
    tree = ast.parse(source)
    function = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "_source_label")
    namespace = {"re": re}
    exec(compile(ast.Module([function], []), "model_manager._source_label", "exec"),  # nosec B102
         namespace)
    label = namespace["_source_label"]
    release = "https://github.com/akharroubi/AerialLidarClassifier/releases/download"
    assert label(f"{release}/v1.2/litept_l_mls_5cm_fp16.pth") == "github.com (release v1.2)"
    assert label("https://github.com/NRCan/TreeAIBox/releases/download/v1.0/"
                 "urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth") == "github.com (release v1.0)"
    assert label("https://relay.example/v1/models/m?token=abc.def") == "relay.example"
    assert label("not an address") == "the download address"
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


@pytest.mark.parametrize("name", ["README.md", "CHANGELOG.md", "metadata.txt",
                                  "THIRD_PARTY_NOTICES.md"])
def test_documents_show_no_parameter_count(name):
    text = (PLUGIN_ROOT / name).read_text(encoding="utf-8")
    assert not re.search(r"\b\d+(?:\.\d+)?\s*M parameters", text), name
