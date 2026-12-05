"""The works the plugin builds on, credited in one place.

The About window and the Processing help show this list. It names the works
and their authors, and no classifier: THIRD_PARTY_NOTICES.md holds the full
notices and licences.
"""

from __future__ import annotations

LITEPT_URL = "https://github.com/prs-eth/LitePT"
TREEAIBOX_URL = "https://github.com/NRCan/TreeAIBox"

# (title, credit, address)
CREDITS = (
    (
        "LitePT",
        "Yuanwen Yue, Damien Robert, Jianyuan Wang, Sunghwan Hong, Jan Dirk Wegner, "
        "Christian Rupprecht and Konrad Schindler, \"LitePT: Lighter Yet Stronger Point "
        "Transformer\", CVPR 2026. Photogrammetry and Remote Sensing Lab, ETH Zurich. "
        "Code under the MIT licence.",
        LITEPT_URL,
    ),
    (
        "TreeAIBox, UrbanFiltering 3D SegFormer",
        "Zhouxin Xi, tested by Charumitha Selvaraj, Natural Resources Canada. Crown "
        "Copyright, Government of Canada, CC BY-NC 4.0. Code adapted and weights "
        "distributed unchanged; use in this plugin permitted by the authors.",
        TREEAIBOX_URL,
    ),
)


def credits_html() -> str:
    """One paragraph for a help text: "Built on ..." with a link per work."""
    works = " ".join(
        f'<b>{title}</b>: {credit} <a href="{url}">{url}</a>.'
        for title, credit, url in CREDITS
    )
    return f"The plugin builds on the work of others. {works}"
