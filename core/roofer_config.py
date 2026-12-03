"""The version of roofer the 3D buildings tool runs, and where it comes from.

roofer (https://github.com/3DBAG/roofer) is the building reconstruction
program of the 3DBAG project, developed by 3DGI and the 3D geoinformation
group of TU Delft and published under the GNU GPL version 3. The plugin
does not contain it: the official release archive for the computer's
system is downloaded at the first run of the tool, checked against the
SHA-256 below and unpacked next to the plugin's environments
(utils/roofer_program.py). It then runs as a separate program.

One version is pinned on purpose. A newer roofer is adopted by changing
this file in a new version of the plugin, after the tool's checks have
run against it: users never get a version the plugin was not tested with.
The sizes and checksums are those GitHub publishes for the release files.
"""

VERSION = "1.1.0-beta.2"
HOMEPAGE = "https://github.com/3DBAG/roofer"
LICENSE = "GPL-3.0"
CREDIT = ("roofer {version}, the building reconstruction program of 3DBAG "
          "(3DGI and TU Delft), GNU GPL version 3").format(version=VERSION)
RELEASE_URL = f"{HOMEPAGE}/releases/download/v{VERSION}/"

# (system, machine) -> (file name, size in bytes, SHA-256)
ASSETS = {
    ("windows", "x86_64"): (
        f"roofer-windows-x86_64-v{VERSION}.zip", 17001081,
        "b56b6ac9dfbfbdf8d07aa2ae20a2b50d9143225ff39da4cdcb69ba13e93db394"),  # noqa: E501  # pragma: allowlist secret
    ("linux", "x86_64"): (
        f"roofer-linux-x86_64-v{VERSION}.tar.gz", 25409104,
        "d9535d349c20ec87e2b7525e9bbe48b84a5913d67c65e77005a855eecb1b17a1"),  # noqa: E501  # pragma: allowlist secret
    ("macos", "arm64"): (
        f"roofer-macOS-arm64-v{VERSION}.tar.gz", 19702478,
        "32e4acc6734a128baa6021c1f230b9500f9cfcf9615e999f1b5aa4d1cbaffe5a"),  # noqa: E501  # pragma: allowlist secret
}

# Class codes roofer is told to read (ASPRS standard).
GROUND_CLASS = 2
BUILDING_CLASS = 6

# Field of the footprints that gives roofer the roof elevation of a LoD 1.1
# block for a building in which it finds no roof plane (--h-roof-attribute);
# the same name as ROOF_FALLBACK_FIELD in tools/buildings3d.py.
ROOF_FALLBACK_FIELD = "fallback_h_roof"

# Packages of the step that turns roofer's output into the delivery
# (tools/buildings3d_finish.py), on top of the base set of the tools
# environment: (import name, requirement).
PACKAGES = (("pyogrio", "pyogrio>=0.7.2"),)
