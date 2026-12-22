"""The works the plugin builds on, credited in one place.

The About window and the Processing help show this list. It names the works
and their authors, and no classifier: THIRD_PARTY_NOTICES.md holds the full
notices and licences.
"""

from __future__ import annotations

LITEPT_URL = "https://github.com/prs-eth/LitePT"
TREEAIBOX_URL = "https://github.com/NRCan/TreeAIBox"
SCATR_ITS_URL = "https://doi.org/10.48550/arXiv.2611.26715"
FORESTFORMER3D_URL = "https://github.com/SmartForest-no/ForestFormer3D"
FORPT_URL = "https://github.com/prs-eth/ForPT"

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
    (
        "SCATR-ITS",
        "Lassi Ruoppa, Verneri Seppänen, Antero Kukko and Juha Hyyppä, Finnish Geospatial "
        "Research Institute FGI and Aalto University, \"SCATR-ITS: a scalable transformer "
        "for large-area individual tree segmentation from LiDAR point clouds\", preprint "
        "arXiv:2611.26715, 2026. The tree segmentation model is theirs: "
        "the weights they published (github.com/ruoppa/scatr_its), converted to files that "
        "hold tensors only, not retrained. Code under the MIT licence; the parts derived "
        "from ForestFormer3D are under CC BY-NC 4.0 (non-commercial use). Ported to run "
        "with PyTorch and spconv alone; downloaded separately, not part of the plugin.",
        SCATR_ITS_URL,
    ),
    (
        "ForestFormer3D",
        "Binbin Xiang, Maciej Wielgosz, Stefano Puliti, Kamil Král, Martin Krůček, "
        "Azim Missarov and Rasmus Astrup, \"ForestFormer3D: A Unified Framework for "
        "End-to-End Segmentation of Forest LiDAR 3D Point Clouds\", ICCV 2025. Code under "
        "CC BY-NC 4.0.",
        FORESTFORMER3D_URL,
    ),
    (
        "ForPT",
        "Yuanwen Yue, Stefano Puliti, Damien Robert, Atakan Topalo\u011flu, Binbin Xiang, "
        "Maciej Wielgosz, Jan Dirk Wegner, Rasmus Astrup, Christian Rupprecht and Konrad "
        "Schindler, Photogrammetry and Remote Sensing Lab, ETH Zurich, \"ForPT\" (Toward "
        "a foundation model for forest point clouds), preprint arXiv:2609.24787, 2026. The "
        "wood and leaf model and the tree segmentation model are theirs. Wood and leaf: the "
        "ground, wood and leaf weights they published (huggingface.co/prs-eth/ForPT), "
        "converted to a file that holds tensors only, not retrained. Tree segmentation: "
        "their tree instance model, its weights downloaded unchanged from "
        "huggingface.co/prs-eth/ForPT at first use (not redistributed by the plugin); its "
        "instance head is their adaptation of ForestFormer3D. Code under the MIT licence; "
        "the backbone and the instance head are ported to run with PyTorch and spconv "
        "alone. Both trained on FOR-instanceV2 (Xiang et al., the ForestFormer3D data, "
        "zenodo.org/records/16742708).",
        FORPT_URL,
    ),
)


def credits_html() -> str:
    """One paragraph for a help text: "Built on ..." with a link per work."""
    works = " ".join(
        f'<b>{title}</b>: {credit} <a href="{url}">{url}</a>.'
        for title, credit, url in CREDITS
    )
    return f"The plugin builds on the work of others. {works}"
