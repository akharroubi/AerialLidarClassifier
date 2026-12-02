"""A reload of the plugin as QGIS makes it, for the QGIS checks.

qgis.utils.reloadPlugin, an update from the Plugin Manager and turning the
plugin off and on all call qgis.utils._unloadPluginModules: every module of
the plugin that its import hook recorded is removed from sys.modules, and
the next import makes new ones (new module globals, new classes), while the
code already running keeps the old ones. The hook records each module of the
package imported by an import statement, which is every module of this
plugin in sys.modules; ``unload_modules`` records them the same way and
calls QGIS's own function.

Needs QGIS's Python (qgis.utils). Nothing of the user's is read or written.
"""
import importlib
import sys


def _package_modules(package):
    return sorted(name for name in sys.modules
                  if name == package or name.startswith(package + "."))


class Reload:
    """``unload_modules()`` removes the plugin's modules as QGIS does;
    ``module(name)`` imports one again (the new copy); ``restore()`` puts
    the modules of before back, for the checks that follow."""

    def __init__(self, package):
        self.package = package
        self.saved = {}
        self.path = list(sys.path)

    def unload_modules(self):
        import qgis.utils
        names = _package_modules(self.package)
        if not names:
            raise AssertionError(f"no module of {self.package} is loaded")
        self.saved = {name: sys.modules[name] for name in names}
        # What qgis.utils._import records for a plugin package.
        qgis.utils._plugin_modules[self.package] = set(names)
        qgis.utils._unloadPluginModules(self.package)
        left = _package_modules(self.package)
        if left:
            raise AssertionError(f"modules left after the unload: {left}")
        return len(names)

    def module(self, name):
        return importlib.import_module(f"{self.package}.{name}")

    def restore(self):
        import qgis.utils
        qgis.utils._plugin_modules.pop(self.package, None)
        for name in _package_modules(self.package):
            del sys.modules[name]
        sys.modules.update(self.saved)
        sys.path[:] = self.path
