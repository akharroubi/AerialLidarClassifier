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
    r"|https://github\.com/NRCan/TreeAIBox[\w./-]*"
    r"|https://github\.com/prs-eth/LitePT[\w./-]*"
    r"|urbanfiltering_als_esegformer3D_[A-Za-z0-9_]+(?:\.pth|\.json)?"
    r"|segformer3d_urbanfiltering"
    r"|litept_l_[a-z0-9_]+(?:\.pth|\.json)?"
    r"|\blitept_dependency_status\b"
    r"|core[/.]backends[/.](?:litept|segformer)(?:\.py)?"
    r"|core[/.]litept(?:[/.][\w./]+)?/?"
    r"|core[/.]segformer3d(?:\.py)?"
    r"|LICENSE\.upstream"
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
    assert not FORBIDDEN.search(_strip(
        "import its litept_l_power_20cm_fp16.pth file (in the models/litept_l_power_20cm folder)"))
    assert not FORBIDDEN.search(_strip(
        "https://github.com/NRCan/TreeAIBox/releases/download/v1.0/"
        "urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth"))


def test_model_cards_show_neutral_names():
    for card_path in sorted((PLUGIN_ROOT / "core").glob("litept_l_*.json")):
        card = json.loads(card_path.read_text(encoding="utf-8"))
        for key in ("display_name", "copyright"):
            assert not FORBIDDEN.search(str(card.get(key, ""))), (card_path.name, key)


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
            # The credit of the first release, which had one model.
            lines = [line for line in lines if "TreeAIBox" not in line and "SegFormer" not in line]
        if heading.startswith("[1.4.1]"):
            # 1.4.1 says where the works are credited.
            lines = [line for line in lines if "credit" not in line.lower()
                     and "paper" not in line.lower()]
        problems += [f"## {heading}: {line}" for line in lines]
    assert not problems, "\n".join(problems)


def test_store_text_names_the_works_in_one_credit_sentence():
    parser = configparser.ConfigParser()
    parser.read(PLUGIN_ROOT / "metadata.txt", encoding="utf-8")
    general = parser["general"]
    for key in ("name", "description", "tags", "changelog"):
        lines = _named_lines(general.get(key, ""))
        if key == "changelog":
            lines = [line for line in lines if "credit" not in line.lower()
                     and "paper" not in line.lower()]
        assert not lines, (key, lines)
    about = " ".join(general.get("about", "").split())
    credit = ("Builds on LitePT (ETH Zurich) and TreeAIBox (Natural Resources Canada); "
              "see About and the README credits.")
    assert about.count(credit) == 1, about
    assert not FORBIDDEN.search(_strip(about.replace(credit, " "))), about


@pytest.mark.parametrize("name", ["README.md", "CHANGELOG.md", "metadata.txt",
                                  "THIRD_PARTY_NOTICES.md"])
def test_documents_show_no_parameter_count(name):
    text = (PLUGIN_ROOT / name).read_text(encoding="utf-8")
    assert not re.search(r"\b\d+(?:\.\d+)?\s*M parameters", text), name
