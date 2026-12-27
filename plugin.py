"""Main plugin class for Aerial LiDAR Classifier.

The plugin contributes:
  - a toolbar and a menu with one checkable button per classifier
    (core/registry.py: Airborne, Mobile mapping, Railway, Power lines).
    They all drive the same classification panel, docked on the right,
    which shows the classifier of the button last clicked,
  - one button per tool (``TOOLS``: building footprints, class from
    polygons, 3D buildings, forest inventory, wood and leaf separation, profiles and
    cross-sections, tree segmentation), each with its own
    panel stacked as a tab on the first,
  - a Processing provider registered with the QGIS Processing registry,
  - menu actions for opening the documentation, the About dialog and
    for clearing GPU memory.

All heavy imports (torch, laspy...) are deferred so loading the plugin
is cheap and does not depend on the AI stack being installed.
"""

import os
import webbrowser

from qgis.PyQt.QtCore import QObject, Qt, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction, QMessageBox
from qgis.core import QgsApplication, QgsFeedback, QgsTask, Qgis

from . import tr
from .config import PLUGIN_NAME
from .core.registry import CLASSIFIERS, get_classifier
from .utils.logger import log_info, log_warning
from .utils.tasks import after_finished
import logging

_LOG = logging.getLogger(__name__)


MENU_LABEL = f"&{PLUGIN_NAME}"
DOCS_URL = "https://github.com/akharroubi/AerialLidarClassifier"

# The tools after the classifiers, in toolbar order:
# (key, title, icon in assets/icons, Processing algorithm id, tooltip).
# Each opens a panel built from the parameters of its algorithm
# (gui/tool_panel.py), so the panel and the Processing Toolbox always
# offer the same options and run the same code.
TOOLS = (
    ("footprints", "Building footprints", "footprints", "aeriallidar:buildingfootprints",
     "Extract building footprints (roof outline and wall footprint) from a "
     "classified point cloud; an unclassified one is classified first."),
    ("polygon_class", "Class from polygons", "polygon_class", "aeriallidar:classfrompolygons",
     "Give a class (water, for example) to the points inside the polygons of a "
     "vector layer."),
    ("buildings3d", "3D buildings (LoD2)", "buildings3d", "aeriallidar:buildings3d",
     "Reconstruct a 3D model of every building from a classified point cloud and "
     "building footprints, as CityJSON and GeoPackage."),
    ("forest", "Forest inventory", "forest", "aeriallidar:forestinventory",
     "Segment the trees of a forest point cloud from a tripod (TLS) or a mobile or "
     "handheld scanner (MLS) and measure stems, heights, crowns, crown volumes and stand "
     "figures. Drone and airborne scans are coming. Needs a computer with an NVIDIA GPU."),
    ("woodleaf", "Wood and leaf separation", "woodleaf", "aeriallidar:woodleafseparation",
     "Give every point of a dense forest point cloud the class ground, wood (stems and "
     "branches) or leaf. For terrestrial, mobile, handheld or dense drone scans where the "
     "stems are visible; sparse airborne data is not suitable. On leaf-off (winter) scans "
     "the fine branches come out as leaf. Needs a computer with an NVIDIA GPU."),
    ("profiles", "Profiles and cross-sections", "profiles", "aeriallidar:profiles",
     "Draw the ground along an axis and at cross-sections from a classified point cloud: "
     "terrain lines as vector layers, a table of points and CAD drawings (DXF)."),
    ("treeseg", "Tree segmentation", "treeseg", "aeriallidar:treesegmentation",
     "Separate the individual trees of a forest point cloud (a number per tree) and give "
     "every point the class ground, wood or leaf, with tree tops and crown outlines as "
     "layers. For terrestrial, mobile, handheld or drone scans of forest plots. Needs a computer with an NVIDIA GPU."),
    ("powerlines", "Power line clearance", "powerlines", "aeriallidar:powerlineclearance",
     "Find the conductors, supports and spans of overhead lines in a classified point cloud "
     "and measure how close trees, buildings and the ground are to them. Check and correct "
     "each conductor in profile and in cross-section."),
)


def _task_flags():
    """Cancellable (QGIS exit) and left out of the task list in the status bar."""
    from .utils.compat import scoped_enum
    flags = scoped_enum(QgsTask, "Flag", "CanCancel")
    try:
        flags = flags | scoped_enum(QgsTask, "Flag", "Hidden")
    except AttributeError:
        _LOG.debug("This QGIS has no hidden tasks", exc_info=True)
    return flags


def _running_places_tasks() -> set:
    """Running _FreePlacesTask objects. Their Python side must outlive the
    plugin instance that started them, and this module too: a reload or an
    update removes the plugin's modules from sys.modules and imports them
    again (qgis.utils._unloadPluginModules), while the task goes on. The
    set is kept for the QGIS session (core.run_lock.session_object), so
    the new instance finds a task started by the old one."""
    from .core.run_lock import session_object
    return session_object("licence_places_tasks_v1", set)


_PLACES_TASKS = _running_places_tasks()


class _FreePlacesTask(QgsTask):
    """Frees, in a thread of the QGIS task manager, the places at the licence
    service still held by keys removed from this computer without internet
    (utils.licence.free_pending_removals_quietly, which never raises). Then
    calls ``done(freed)`` in the QGIS window, unless it was set to None."""

    def __init__(self):
        super().__init__("Free the licence places of removed keys", _task_flags())
        self.done = None
        self.freed = False
        # Cancelled with the task (QGIS is closing): the request under way
        # stops waiting for the licence service and writes nothing more
        # (utils.licence.stoppable); the places are asked again at the next start.
        self.stop = QgsFeedback()

    def cancel(self):
        self.stop.cancel()
        super().cancel()

    def run(self):
        try:
            from .utils import licence
            with licence.stoppable(self.stop):
                self.freed = bool(licence.free_pending_removals_quietly())
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
            self.freed = False
        return True

    def finished(self, _result):
        _PLACES_TASKS.discard(self)
        # Told from the event loop, never from inside ``finished`` (utils.tasks).
        after_finished(lambda: self._tell())

    def _tell(self):
        done, self.done = self.done, None
        if done is not None:
            try:
                done(self.freed)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)


def _running_check_tasks() -> set:
    """Running _QuietCheckTask objects, kept for the QGIS session like
    ``_running_places_tasks``."""
    from .core.run_lock import session_object
    return session_object("licence_check_tasks_v1", set)


_CHECK_TASKS = _running_check_tasks()


class _QuietCheckTask(QgsTask):
    """The quiet check of the licence (utils.licence.refresh_quietly, which
    never raises), in a thread of the QGIS task manager: the QGIS window
    never waits for the licence service when a members' classifier is
    opened. Then calls ``done()`` in the QGIS window, unless it was set to
    None."""

    def __init__(self):
        super().__init__("Check the licence of the members' models", _task_flags())
        self.done = None
        # As _FreePlacesTask: a cancelled check stops waiting and writes
        # nothing; the keys are asked about again at the next check.
        self.stop = QgsFeedback()

    def cancel(self):
        self.stop.cancel()
        super().cancel()

    def run(self):
        try:
            from .utils import licence
            with licence.stoppable(self.stop):
                licence.refresh_quietly()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        return True

    def finished(self, _result):
        _CHECK_TASKS.discard(self)
        # Told from the event loop, never from inside ``finished`` (utils.tasks).
        after_finished(lambda: self._tell())

    def _tell(self):
        done, self.done = self.done, None
        if done is not None:
            try:
                done()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)


class _LicenceFileWatcher(QObject):
    """Brings to the QGIS window the news that the licence file, held by
    another program when the window read it, was read again: ``heard`` is
    called from another thread (utils.licence.when_read), and ``read`` is
    delivered in the QGIS window."""

    read = pyqtSignal()

    def heard(self):
        try:
            self.read.emit()
        except RuntimeError:            # deleted meanwhile (the plugin unloaded)
            _LOG.debug("Ignored non-fatal error", exc_info=True)


class AerialLidarClassifierPlugin:
    """QGIS plugin entry point."""

    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.icon_path = os.path.join(self.plugin_dir, "icon.png")

        self.actions = []
        self.toolbar = None

        # Dock + provider are created lazily so the AI stack is only
        # touched when the user actually opens the plugin.
        self.dock = None
        self._dock_in_front = False
        self.classifier_actions = {}   # classifier id -> checkable QAction
        self.tool_actions = {}         # tool key -> checkable QAction
        self.tool_docks = {}           # tool key -> QDockWidget (first click)
        self.line_review = None        # Check conductors, the review of a power line result
        self.provider = None
        # ("classifier", id or None): the classifier the user asked for
        # when Setup had to run first; opened when it succeeds.
        self._pending_open = None
        self._deps_status_msg = ""

        # Dependency-install dock + worker (lazy).
        self._deps_dock = None
        self._deps_worker = None
        self._deps_available = False

        # Says when a theme change gives the icons another ink (initGui).
        self._palette_watcher = None

        # The task that frees the licence places of keys removed without
        # internet (_free_licence_places); None when none runs for us.
        self._places_task = None
        # The task of the quiet licence check (_check_licence_quietly), and
        # the licence window (kept while one of its requests is under way).
        self._check_task = None
        self._licence_dialog = None
        # The access notice of a locked members' classifier while it is on
        # screen (_show_access_dialog); None otherwise.
        self._access_notice = None
        # Follows the licence file read again after another program held it
        # (the buttons, menu and panel then follow it): see initGui.
        self._licence_watcher = None
        self._licence_heard = None
        # Fires when the last key unlocking a members' classifier ends by
        # itself (its end date and days of grace, or too long without an
        # answer): the buttons, the menu and an open panel lock at once,
        # with no click and no answer of the licence service.
        self._deadline_timer = None
        # Looks at the date of the licence file (another QGIS window may write it).
        self._licence_look_timer = None
        self._licence_stamp = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initGui(self):  # noqa: N802 - QGIS API
        self.toolbar = self.iface.addToolBar(PLUGIN_NAME)
        self.toolbar.setObjectName("AerialLidarClassifierToolbar")

        from .gui.icons import classifier_icon, tool_icon

        # One checkable button per classifier. They share one panel: the
        # checked button is the classifier that panel shows.
        for classifier in CLASSIFIERS:
            action = self._add_action(
                classifier_icon(classifier),
                tr(classifier.list_label),
                lambda _checked=False, _id=classifier.id: self.open_classifier(_id),
                checkable=True,
                add_to_toolbar=True,
                tooltip=tr(self._classifier_tip(classifier)),
            )
            self.iface.addPluginToMenu(MENU_LABEL, action)
            self.classifier_actions[classifier.id] = action

        self._add_separator(toolbar=True)
        for key, title, icon, _algorithm, tip in TOOLS:
            action = self._add_action(
                tool_icon(icon),
                tr(title),
                lambda _checked=False, _key=key: self.open_tool(_key),
                checkable=True,
                add_to_toolbar=True,
                tooltip=tr(tip),
            )
            self.iface.addPluginToMenu(MENU_LABEL, action)
            self.tool_actions[key] = action
        self._add_separator()

        # Secondary actions (menu only)
        clear_gpu = self._add_action(
            QIcon(":/images/themes/default/mActionRefresh.svg"),
            tr("Clear GPU memory"),
            self.clear_gpu_memory,
            tooltip=tr("Release cached GPU memory (CUDA only)"),
        )
        self.iface.addPluginToMenu(MENU_LABEL, clear_gpu)
        repair = self._add_action(
            QIcon(":/images/themes/default/mActionRefresh.svg"),
            tr("Repair dependencies"), self._repair_dependencies,
        )
        self.iface.addPluginToMenu(MENU_LABEL, repair)

        help_action = self._add_action(
            QIcon(":/images/themes/default/mActionHelpContents.svg"),
            tr("Help / Documentation"),
            self._open_docs,
        )
        self.iface.addPluginToMenu(MENU_LABEL, help_action)
        from .widgets.cohort_card import open_cohort
        training = self._add_action(
            QIcon(":/images/themes/default/mActionHelpContents.svg"),
            tr("See the Cohort (it funds the next models)"), lambda: open_cohort("menu"),
        )
        self.iface.addPluginToMenu(MENU_LABEL, training)

        from .core import licence_config
        if licence_config.available():
            licence_action = self._add_action(
                QIcon(":/images/themes/default/mActionPropertiesWidget.svg"),
                tr("Licence of the members' models..."),
                self.open_licence_dialog,
            )
            self.iface.addPluginToMenu(MENU_LABEL, licence_action)
            self._watch_licence()

        about_action = self._add_action(
            QIcon(":/images/themes/default/mActionPropertiesWidget.svg"),
            tr("About..."),
            self._show_about,
        )
        self.iface.addPluginToMenu(MENU_LABEL, about_action)

        # A theme change while QGIS runs (light to dark or back): the icons
        # drawn in the plugin's ink are asked for again in the new ink.
        from .gui.icons import PaletteWatcher
        self._palette_watcher = PaletteWatcher()
        self._palette_watcher.ink_changed.connect(self._refresh_icons)

        # The dock must stay usable even if the provider cannot register.
        try:
            self.initProcessing()
        except Exception as exc:
            log_warning(f"Could not register the Processing provider: {exc}")

        try:
            self._free_licence_places()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        try:
            self._warn_damaged_licence_file()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    def initProcessing(self):  # noqa: N802 - QGIS headless entry point
        if self.provider is not None:
            return
        from .processing.provider import AerialLidarProvider
        provider = AerialLidarProvider()
        if not QgsApplication.processingRegistry().addProvider(provider):
            raise RuntimeError(f"Could not register the {PLUGIN_NAME} Processing provider.")
        self.provider = provider

    def unload(self):
        # The licence places go on being freed; the answer no longer comes here.
        if self._places_task is not None:
            self._places_task.done = None
            self._places_task = None
        # The same for a quiet check and for a request of the licence window.
        if self._check_task is not None:
            self._check_task.done = None
            self._check_task = None
        self._drop_licence_dialog()
        if self._deadline_timer is not None:
            try:
                self._deadline_timer.stop()
                self._deadline_timer.timeout.disconnect(self.refresh_locks)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self._deadline_timer = None
        if self._licence_look_timer is not None:
            try:
                self._licence_look_timer.stop()
                self._licence_look_timer.timeout.disconnect(self._look_at_licence_file)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self._licence_look_timer = None
        if self._licence_watcher is not None:
            try:
                from .utils import licence
                licence.stop_hearing(self._licence_heard)
                self._licence_watcher.read.disconnect(self.refresh_locks)
                self._licence_watcher.deleteLater()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self._licence_watcher = None
            self._licence_heard = None
        if self._access_notice is not None:
            try:
                self._access_notice["dialog"].reject()
            except RuntimeError:
                _LOG.debug("The access notice no longer exists", exc_info=True)

        if self._palette_watcher is not None:
            try:
                self._palette_watcher.ink_changed.disconnect(self._refresh_icons)
                self._palette_watcher.deleteLater()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self._palette_watcher = None

        # Stop any in-flight install worker
        if self._deps_worker and self._deps_worker.isRunning():
            try:
                self._deps_worker.cancel()
                self._deps_worker.progress.disconnect(self._on_install_progress)
                self._deps_worker.completed.disconnect(self._on_install_finished)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._deps_worker = None

        # Tear down the deps dock if it's still open
        if self._deps_dock is not None:
            try:
                self.iface.removeDockWidget(self._deps_dock)
                self._deps_dock.deleteLater()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self._deps_dock = None

        # Tear down the tool panels (each cancels its own run)
        for dock in list(self.tool_docks.values()):
            try:
                dock.visibilityChanged.disconnect()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            try:
                dock.shutdown()
                self.iface.removeDockWidget(dock)
                dock.deleteLater()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        self.tool_docks = {}
        if self.line_review is not None:
            try:
                self.line_review.shutdown()
                self.iface.removeDockWidget(self.line_review)
                self.line_review.deleteLater()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self.line_review = None

        # Tear down the main dock (it owns running tasks). removeDockWidget
        # sends no closeEvent: shutdown() saves the settings and cancels the
        # run, so it does not go on unseen while a new panel looks idle.
        if self.dock is not None:
            try:
                if self.dock.shutdown():
                    self.iface.messageBar().pushMessage(
                        PLUGIN_NAME,
                        tr("The classification in progress was cancelled because the plugin "
                           "was reloaded, updated or turned off. Files it had finished are "
                           "kept. Run it again for the others: a run started before it has "
                           "stopped waits for it, which can take a moment (it finishes the "
                           "step under way first)."),
                        level=Qgis.MessageLevel.Warning, duration=0,
                    )
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            try:
                self.iface.removeDockWidget(self.dock)
                self.dock.deleteLater()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self.dock = None

        # Remove menu / toolbar items
        for action in self.actions:
            try:
                self.iface.removePluginMenu(MENU_LABEL, action)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            if self.toolbar:
                self.toolbar.removeAction(action)

        if self.toolbar:
            del self.toolbar
            self.toolbar = None

        # Unregister Processing provider
        if self.provider:
            try:
                QgsApplication.processingRegistry().removeProvider(self.provider)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            self.provider = None

        self.actions = []
        self.classifier_actions = {}
        self.tool_actions = {}
        self._pending_open = None

        # Nothing of the unloaded plugin follows the theme any more.
        try:
            from .gui import theme
            theme.shutdown()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    # ------------------------------------------------------------------
    # Classifier buttons (one shared panel, with dependency gate)
    # ------------------------------------------------------------------

    @staticmethod
    def _in_front(dock) -> bool:
        """Visible and not hidden behind another tab of the same dock area."""
        return dock is not None and dock.isVisible() and not dock.visibleRegion().isEmpty()

    def open_classifier(self, classifier_id=None):
        """Show the classification panel on ``classifier_id``.

        A second click on the button of the classifier already in front
        hides the panel. ``None`` keeps the classifier the panel last showed.
        """
        dock = self.dock
        if (dock is not None and self._in_front(dock)
                and classifier_id in (None, dock.classifier_id)):
            dock.hide()
            return

        classifier = get_classifier(classifier_id) if classifier_id else None
        if classifier is not None and classifier.access:
            # A members' classifier: the daily check of the licence, if one is
            # due, in a task. The panel opens at once on what the licence file
            # says now, and follows the answer when it comes.
            self._check_licence_quietly(classifier.id)
        if not self._deps_ready():
            if classifier is not None and classifier.locked:
                # Nothing of a members-only classifier runs here: installing
                # PyTorch first would only delay the same notice.
                self._sync_actions()
                if not self._show_access_dialog(classifier):
                    return
                # Unlocked while the notice was on screen (the quiet check
                # found the key extended, or a key was entered): the click
                # goes on by itself, as for an unlocked classifier.
            self._pending_open = ("classifier", classifier_id)
            self._ensure_dependencies()
            self._sync_actions()
            return

        self._show_classifier(classifier_id)

    def _check_licence_quietly(self, classifier_id):
        """Start the quiet check of the licence when one is due (about once a
        month, see utils.licence), away from the QGIS window: a licence
        service that answers slowly, or not at all, never holds the window.
        When the answer changes what is unlocked, the buttons, menu and panel
        follow (the check may have changed another classifier's key too)."""
        self._tell_model_updates(classifier_id)
        from .utils import licence
        if not licence.check_due():
            return
        # One check at a time, also across a reload of the plugin.
        task = next(iter(_CHECK_TASKS), None)
        before = [item.locked for item in CLASSIFIERS]
        if task is None:
            task = _QuietCheckTask()
            _CHECK_TASKS.add(task)
            task.done = lambda: self._on_licence_checked(before, classifier_id)
            if not QgsApplication.taskManager().addTask(task):
                _CHECK_TASKS.discard(task)
                task.done = None
                return
        else:
            task.done = lambda: self._on_licence_checked(before, classifier_id)
        self._check_task = task

    def _on_licence_checked(self, before, classifier_id):
        """In the QGIS window (QgsTask.finished), after the quiet check."""
        self._check_task = None
        locked_before = dict(zip((item.id for item in CLASSIFIERS), before))
        changed = [item.locked for item in CLASSIFIERS] != before
        if changed or self._locks_on_screen_differ():
            # Buttons, menu and the classification panel (which redraws the
            # classifier it shows: lock screen, header, status, Run button).
            # Also when nothing changed since ``before`` but the screen no
            # longer says what the licence says: the end of a key may have
            # locked them while the check was under way, and an answer that
            # extends the key unlocks them again. Nothing is raised or brought
            # in front.
            self.refresh_locks()
        else:
            # A key extended by the answer moves the moment the panel locks by itself.
            self._schedule_lock_refresh()
        self._refresh_access_notice(checked=True)
        self._tell_model_updates(classifier_id)
        if changed:
            self._say_lock_change(classifier_id, locked_before.get(classifier_id))
            self._follow_lock_in_setup()

    def _locks_on_screen_differ(self) -> bool:
        """Do the toolbar buttons, or the classifier the panel shows, say a
        lock other than the one the licence gives now?"""
        for classifier in CLASSIFIERS:
            action = self.classifier_actions.get(classifier.id)
            if action is not None and action.text() != tr(classifier.list_label):
                return True
        shown = getattr(self.dock, "_shown_lock", None) if self.dock is not None else None
        if shown is None:
            return False
        try:
            return get_classifier(shown[0]).locked != shown[1]
        except KeyError:
            return False

    def _refresh_access_notice(self, checked=False):
        """The access notice on screen follows the licence: it goes by itself
        when its classifier is unlocked (the click that opened it then goes
        on, see open_classifier), and shows the classifier again otherwise.
        ``checked``: the quiet check has ended."""
        shown = self._access_notice
        if shown is None:
            return
        try:
            classifier = get_classifier(shown["classifier_id"])
            if checked:
                shown["checking"].hide()
            if classifier.locked:
                shown["notice"].set_classifier(classifier)
            else:
                shown["unlocked"] = True
                shown["dialog"].accept()
        except RuntimeError:
            _LOG.debug("The access notice no longer exists", exc_info=True)

    def _say_lock_change(self, classifier_id, was_locked):
        """The quiet check changed the lock of the classifier it was started
        for: said in the QGIS message bar, with the reason when the licence
        ended (the lock screen says where a key is obtained, not why this one
        stopped)."""
        try:
            classifier = get_classifier(classifier_id)
        except KeyError:
            return
        if was_locked is None or classifier.locked == was_locked:
            return
        if not classifier.locked:
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                tr("The {name} is unlocked: its licence was checked with the licence "
                   "service just now.").format(name=classifier.display_name),
                level=Qgis.MessageLevel.Info, duration=12)
            return
        from .utils import licence
        reason = ""
        for entry in licence.licences():
            if classifier_id in (entry.get("entitlements") or []):
                kind, sentence = licence.describe_entry(entry)
                if kind != "active":
                    reason = " " + sentence
                    break
        self.iface.messageBar().pushMessage(
            PLUGIN_NAME,
            tr("The licence of the {name} is no longer active on this computer.{reason} Its "
               "state is in Plugins > LiDAR AI Classifier > Licence of the members' "
               "models.").format(name=classifier.display_name, reason=reason),
            level=Qgis.MessageLevel.Warning, duration=0)

    def _follow_lock_in_setup(self):
        """The Setup panel was opened for a members' classifier that the quiet
        check has now locked: it gives way to the access notice, as a click
        on a locked classifier does (installing PyTorch first would only
        delay the same notice). Not while an installation runs, and not when
        the user has gone on to something else (another classifier asked for,
        the Setup panel closed)."""
        pending = self._pending_open
        if not pending or pending[0] != "classifier" or not pending[1]:
            return
        try:
            classifier = get_classifier(pending[1])
        except KeyError:
            return
        if not classifier.locked:
            return
        installing = bool(self._deps_worker and self._deps_worker.isRunning())
        dock = self._deps_dock
        try:
            showing = dock is not None and dock.isVisible()
        except RuntimeError:
            showing = False
        if installing or not showing:
            return
        self._pending_open = None
        self._close_deps_dock()
        self._sync_actions()
        # Once this call (the end of the check task) has returned.
        from qgis.PyQt.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._show_access_if_still_locked(classifier.id))

    def _show_access_if_still_locked(self, classifier_id):
        try:
            classifier = get_classifier(classifier_id)
            if classifier.locked and self._access_notice is None and self.toolbar is not None:
                if self._show_access_dialog(classifier):
                    self.open_classifier(classifier_id)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    def _tell_model_updates(self, classifier_id):
        """Say, once per session, that the licence service holds a newer model
        of this classifier than this version of the plugin carries."""
        try:
            from .utils import licence
            told = self.__dict__.setdefault("_told_model_updates", set())
            for update in licence.model_updates():
                if update["classifier"] != classifier_id or update["model"] in told:
                    continue
                told.add(update["model"])
                self.iface.messageBar().pushMessage(
                    PLUGIN_NAME, update["text"], level=Qgis.MessageLevel.Info, duration=15)
        except Exception:
            import logging
            logging.getLogger(__name__).debug("Ignored non-fatal error", exc_info=True)

    def _show_classifier(self, classifier_id=None):
        """Bring the classification panel in front (the environment is ready)."""
        self._create_dock_if_needed()
        if classifier_id:
            # False while a run is in progress: the panel says so itself,
            # and stays on the classifier that is running.
            self.dock.set_classifier(classifier_id)
        # Reopened on the same classifier: its lock is looked at again (a key
        # may have ended while the panel was hidden).
        self.dock.refresh_lock()
        self.dock.show()
        self.dock.raise_()
        self._dock_in_front = True
        self._sync_actions()

    def _sync_actions(self, *_args):
        """Check the button of the classifier in front, uncheck the others."""
        current = (self.dock.classifier_id
                   if self.dock is not None and self._dock_in_front else None)
        for classifier_id, action in self.classifier_actions.items():
            action.setChecked(classifier_id == current)

    @staticmethod
    def _classifier_tip(classifier) -> str:
        if classifier.locked:
            return f"{classifier.access} Click for details."
        return classifier.description

    def refresh_locks(self):
        """The licence on this computer changed: buttons, menu and panel follow."""
        from .gui.icons import classifier_icon
        if self._licence_look_timer is not None:
            # Taken before the file is read: a writing that lands in between
            # is seen at the next look (_look_at_licence_file).
            try:
                from .utils import licence
                self._licence_stamp = licence.file_stamp()
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        for classifier in CLASSIFIERS:
            action = self.classifier_actions.get(classifier.id)
            if action is None:
                continue
            action.setIcon(classifier_icon(classifier))
            action.setText(tr(classifier.list_label))
            action.setToolTip(f"<b>{tr(classifier.list_label)}</b><br>"
                              f"{tr(self._classifier_tip(classifier))}")
        if self.dock is not None:
            self.dock.refresh_lock()
        # An access notice on screen (a locked classifier clicked before the
        # environment is installed) follows too.
        self._refresh_access_notice()
        self._schedule_lock_refresh()

    def _watch_licence(self):
        """Keep the buttons, the menu and the panel in step with the licence
        file for as long as the plugin is loaded (``unload`` stops it)."""
        # The QGIS window never waits for a licence file held by another
        # program: it is read again in a thread, and the locks follow then.
        from .utils import licence
        self._licence_watcher = _LicenceFileWatcher()
        self._licence_watcher.read.connect(self.refresh_locks)
        self._licence_heard = self._licence_watcher.heard
        licence.when_read(self._licence_heard)
        self._deadline_timer = QTimer()
        self._deadline_timer.setSingleShot(True)
        self._deadline_timer.timeout.connect(self.refresh_locks)
        self._schedule_lock_refresh()
        # Another QGIS window, or a Processing run in another process, may
        # write the licence file (a key added, removed, or ended by a
        # refund): this window looks at the date of the file and follows.
        self._licence_stamp = licence.file_stamp()
        self._licence_look_timer = QTimer()
        self._licence_look_timer.setInterval(self._LICENCE_LOOK_MS)
        self._licence_look_timer.timeout.connect(self._look_at_licence_file)
        self._licence_look_timer.start()

    # How often this window looks at the date of the licence file. Two seconds:
    # a key that ended in another QGIS window locks here within a few seconds,
    # and one look costs a single query of the file system.
    _LICENCE_LOOK_MS = 2000

    def _look_at_licence_file(self):
        """The licence file was written since the last look (by another QGIS
        window, by a run in another process, or by this window): the buttons,
        the menu, the panel and an open licence window follow what it holds
        now. Only the date and the size of the file are looked at here; the
        licence service is not asked, and a run in progress keeps going (the
        panel locks when it ends, as for a key that ends in this window)."""
        try:
            from .utils import licence
            stamp = licence.file_stamp()
            if stamp == self._licence_stamp:
                return
            self._licence_stamp = stamp
            if self._licence_watcher is None:
                self.refresh_locks()
            else:
                # Also heard by an open licence window (utils.licence.when_read);
                # the watcher brings it to refresh_locks.
                licence.tell_file_changed()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    # Longest wait between two looks at the deadlines: a computer that sleeps,
    # or a clock that is changed, is caught up with at the latest after this.
    _DEADLINE_LOOK_S = 6 * 3600

    def _schedule_lock_refresh(self):
        """Arm the timer for the next moment a members' classifier unlocked now
        locks by itself (utils.licence.access_deadline), one second after it so
        that the lock is certain; stop it when nothing is unlocked."""
        timer = self._deadline_timer
        if timer is None:
            return
        timer.stop()
        import time
        from .utils import licence
        now = time.time()
        deadlines = [d for d in (licence.access_deadline(c.id, now) for c in CLASSIFIERS
                                 if c.access) if d is not None]
        if not deadlines:
            return
        wait = min(max(min(deadlines) - now + 1.0, 1.0), self._DEADLINE_LOOK_S)
        timer.start(int(wait * 1000))

    def _refresh_icons(self, *_args):
        """The theme changed the ink: every toolbar and menu button of the
        plugin, the header of the classification panel and the header of
        every tool panel get their icon again, all in the same ink.

        The classification panel also listens for palette changes itself,
        but only to its own palette: a panel that keeps an older palette
        (QGIS 3 when the application palette is replaced while a UI theme
        style sheet is applied) hears nothing, so its header is redrawn from
        here, like the toolbar."""
        from .gui.icons import classifier_icon, tool_icon
        for classifier in CLASSIFIERS:
            action = self.classifier_actions.get(classifier.id)
            if action is not None:
                action.setIcon(classifier_icon(classifier))
        if self.dock is not None:
            try:
                self.dock.refresh_header()
            except RuntimeError:
                _LOG.debug("The classification panel no longer exists", exc_info=True)
        icon_names = {key: icon for key, _title, icon, _algorithm, _tip in TOOLS}
        for key, action in self.tool_actions.items():
            action.setIcon(tool_icon(icon_names[key]))
        for key, dock in self.tool_docks.items():
            try:
                self._set_tool_header_icon(dock, tool_icon(icon_names[key]))
            except RuntimeError:
                _LOG.debug("The panel of this tool no longer exists", exc_info=True)

    @staticmethod
    def _set_tool_header_icon(dock, icon) -> bool:
        """Put ``icon`` in the header of a tool panel (``ToolDock.header_picture``,
        set by gui/tool_panel.py)."""
        from qgis.PyQt.QtWidgets import QLabel
        picture = getattr(dock, "header_picture", None)
        if not isinstance(picture, QLabel):
            _LOG.debug("No header picture found in the panel %s", dock.objectName())
            return False
        picture.setPixmap(icon.pixmap(picture.size()))
        return True

    def _free_licence_places(self):
        """Keys removed from this computer while the licence service could not
        be reached still hold their place there (utils.licence, "leaving").
        At start, a task asks the service to free them, away from the QGIS
        window, so the key can be activated on another computer without
        opening a members' classifier here first. Nothing is contacted when
        no removal is pending."""
        from .core import licence_config
        from .utils import licence
        if not licence_config.available() or licence.pending_removals() <= 0:
            return
        # A reload or an update while the first attempt runs (started by the
        # instance unloaded, from the modules imported before): that one
        # answers us, no second request is sent.
        task = next(iter(_PLACES_TASKS), None)
        if task is None:
            task = _FreePlacesTask()
            _PLACES_TASKS.add(task)
            task.done = self._on_licence_places_freed
            if not QgsApplication.taskManager().addTask(task):
                _PLACES_TASKS.discard(task)
                return
        else:
            task.done = self._on_licence_places_freed
        self._places_task = task

    def _on_licence_places_freed(self, freed: bool):
        """In the QGIS window (QgsTask.finished): the buttons, menu and panel
        follow the licence file when a place was freed."""
        self._places_task = None
        if freed:
            self.refresh_locks()

    def open_licence_dialog(self, classifier_id=None):
        """Enter, check or remove the licence keys of the members' models.
        ``classifier_id`` is the classifier on screen when the window was asked
        for: the window then says whether a key of this computer covers it."""
        from .dialogs.licence_dialog import LicenceDialog
        if not isinstance(classifier_id, str):        # a menu action passes its "checked" flag
            classifier_id = None
        dialog = self._licence_dialog
        if dialog is not None:
            # The window was closed while one of its requests was under way:
            # the same window comes back, with that request still shown.
            try:
                busy = dialog.is_busy()
            except RuntimeError:
                busy = False
            if not busy:
                self._drop_licence_dialog()
                dialog = None
        if dialog is None:
            dialog = LicenceDialog(self.iface.mainWindow(), classifier_id=classifier_id)
            dialog.changed.connect(self.refresh_locks)
            dialog.reported.connect(self._on_licence_reported)
            self._licence_dialog = dialog
        dialog.exec()
        self.refresh_locks()

    def _on_licence_reported(self, text, is_error):
        """A request of the licence window ended after the window was closed:
        its answer is shown in the QGIS message bar, so that it is not lost."""
        self.refresh_locks()
        if text:
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME, text,
                level=Qgis.MessageLevel.Warning if is_error else Qgis.MessageLevel.Info,
                duration=0 if is_error else 12)

    def _drop_licence_dialog(self):
        """Let go of the licence window (a request it started goes on and
        writes its answer to the licence file)."""
        dialog, self._licence_dialog = self._licence_dialog, None
        if dialog is None:
            return
        try:
            dialog.changed.disconnect(self.refresh_locks)
            dialog.reported.disconnect(self._on_licence_reported)
        except (TypeError, RuntimeError):
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        try:
            dialog.detach()
            dialog.close()
            dialog.deleteLater()
        except RuntimeError:
            _LOG.debug("The licence window no longer exists", exc_info=True)

    def _warn_damaged_licence_file(self):
        """At start, from the licence file alone (nothing is contacted): a
        damaged licence file locks the members' models, which is said in
        plain view with where to recover."""
        from .core import licence_config
        from .utils import licence
        if not licence_config.available():
            return
        problem = licence.storage_problem()
        if problem is None or problem["kind"] != "damaged":
            return
        self.iface.messageBar().pushMessage(
            PLUGIN_NAME,
            tr("The licence file of the members' models is damaged, so the Railway and Power "
               "lines classifiers stay locked. Open Plugins > LiDAR AI Classifier > Licence of "
               "the members' models for the ways to recover."),
            level=Qgis.MessageLevel.Warning, duration=0)

    def _show_access_dialog(self, classifier) -> bool:
        """The access notice of a members-only classifier, without the panel.

        While the quiet check of the licence is under way the notice says so,
        and it follows the answer (_refresh_access_notice): a key found
        extended closes it. Returns True when the classifier is unlocked by
        the time the notice goes (by that check, or by a key entered from
        the notice): the caller then goes on as for an unlocked classifier,
        without a second click."""
        from qgis.PyQt.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout
        from qgis.PyQt.QtCore import Qt
        from .widgets.lock_overlay import LockNotice
        dialog = QDialog(self.iface.mainWindow())
        dialog.setWindowTitle(classifier.display_name)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(16)
        checking = QLabel(tr("Checking the licence of this computer with the licence service..."))
        checking.setWordWrap(True)
        checking.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(checking)
        checking.setVisible(self._check_task is not None)
        notice = LockNotice(parent=dialog)
        notice.set_classifier(classifier)
        key_wanted = []
        notice.key_requested.connect(lambda: (key_wanted.append(True), dialog.accept()))
        layout.addWidget(notice, 0, Qt.AlignmentFlag.AlignHCenter)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.setMinimumWidth(360)
        shown = {"dialog": dialog, "classifier_id": classifier.id, "notice": notice,
                 "checking": checking, "unlocked": False}
        self._access_notice = shown
        try:
            dialog.exec()
        finally:
            self._access_notice = None
        if key_wanted:
            self.open_licence_dialog(classifier.id)
        try:
            dialog.deleteLater()
        except RuntimeError:
            _LOG.debug("The access notice no longer exists", exc_info=True)
        return bool(shown["unlocked"] or key_wanted) and not classifier.locked

    # ------------------------------------------------------------------
    # Tool buttons (one panel each)
    # ------------------------------------------------------------------

    def open_tool(self, key: str):
        """Show the panel of tool ``key`` (``TOOLS``); hide it when in front."""
        dock = self.tool_docks.get(key)
        if dock is not None and self._in_front(dock):
            dock.hide()
            return
        action = self.tool_actions.get(key)
        # No dependency gate: the tools have their own small Python
        # environment (utils/tools_env.py), prepared by the first run. The
        # Forest inventory and Wood and leaf separation tools run in the
        # classifiers' environment: their algorithms say what to do when that
        # one is not ready.
        if dock is None:
            try:
                dock = self._create_tool_dock(key)
            except Exception as exc:
                _LOG.exception("Tool panel creation failed")
                log_warning(f"Could not open the {key} panel: {exc}")
                self.iface.messageBar().pushMessage(
                    PLUGIN_NAME, tr("Could not open the panel: {err}").format(err=exc),
                    level=Qgis.MessageLevel.Warning, duration=10,
                )
                if action is not None:
                    action.setChecked(False)
                return
        dock.show()
        dock.raise_()
        if action is not None:
            action.setChecked(True)

    def _create_tool_dock(self, key: str):
        from .gui.icons import tool_icon
        from .gui.tool_panel import ToolDock
        _key, title, icon, algorithm_id, summary = next(t for t in TOOLS if t[0] == key)
        dock = ToolDock(self.iface, algorithm_id, title, summary, tool_icon(icon),
                        self.iface.mainWindow())
        self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self._tabify(dock)
        dock.visibilityChanged.connect(
            lambda visible, _key=key: self._on_tool_visibility_changed(_key, visible))
        self.tool_docks[key] = dock
        if key == "powerlines":
            dock.result_requested.connect(self.open_line_review)
            dock.completed.connect(self._on_power_lines_measured)
        return dock

    # ------------------------------------------------------------------
    # Check conductors (the review of a power line result)
    # ------------------------------------------------------------------
    def open_line_review(self, folder: str) -> bool:
        """Show the conductors of the result in ``folder``, span by span."""
        from .processing.powerline_algorithm import result_unit
        if self.line_review is None:
            from .gui.line_review import LineReviewDock
            self.line_review = LineReviewDock(self.iface, self.iface.mainWindow())
            self.iface.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.line_review)
            self.line_review.update_requested.connect(self._update_power_lines)
        self.line_review.show()
        self.line_review.raise_()
        return self.line_review.open_folder(folder, result_unit(folder))

    def _update_power_lines(self, folder: str):
        """Measure the result in ``folder`` again with its checked conductors."""
        from .processing.powerline_algorithm import KEPT_CLASSES, typed_in_form, update_parameters
        dock = self.tool_docks.get("powerlines") or self._create_tool_dock("powerlines")
        dock.show()
        dock.raise_()
        form = dock.parameter_values()
        # (The question may read its text as HTML, and the values of the result come out of a file.)
        other = [(what, now, str(then).replace("<", "")) for what, now, then
                 in typed_in_form(form, folder, dock.form_at_last_run)]
        fixed = [item for item in other if item[0] in KEPT_CLASSES]
        other = [item for item in other if item[0] not in KEPT_CLASSES]
        # The conductors of a review were made from the wire and pole classes of the result.
        stay = ("" if not fixed else "An update keeps the checked conductors, and with them the "
                + " and ".join(f"{what} of the result ({then}; the form has {now})" for what, now, then in fixed)
                + ". To use the others, run the tool on the point cloud again.")
        if fixed and not other:
            buttons = QMessageBox.StandardButton
            if QMessageBox.question(dock, "Update distances", f"{stay}\n\nMeasure again with those of the result?",
                                    buttons.Yes | buttons.Cancel, buttons.Yes) != buttons.Yes:
                if self.line_review is not None:
                    self.line_review.not_measured("The distances were not measured again. Your corrections are saved.")
                return
            form = None
        elif other:
            # Distances were typed in the form since: which ones are meant?
            buttons = QMessageBox.StandardButton
            answer = QMessageBox.question(
                dock, "Update distances",
                "The form of the tool has other settings than this result:\n"
                + "\n".join(f"- {what}: {now} in the form, {then} in the result" for what, now, then in other)
                + (f"\n\n{stay}" if stay else "")
                + "\n\nYes: measure with those of the form. No: with those of the result.",
                buttons.Yes | buttons.No | buttons.Cancel, buttons.Yes)
            if answer == buttons.Cancel:
                if self.line_review is not None:
                    self.line_review.not_measured("The distances were not measured again. Your corrections are saved.")
                return
            form = form if answer == buttons.Yes else None
        else:
            form = None
        started = dock.run_with(update_parameters(folder, form))
        if self.line_review is None:
            return
        if started:
            self.line_review.set_measuring(True)
        else:
            self.line_review.not_measured("The distances were not measured again: the panel of the tool says why. Your "
                                          "corrections are saved.")

    def _on_power_lines_measured(self, succeeded: bool, folder: str):
        """The result that is open for review was replaced: show the new one."""
        review = self.line_review
        if review is None or not folder:
            return
        from .gui.line_review import same_place
        shown = review.review is not None and same_place(folder, review.review.folder)
        review.set_measuring(False, "" if succeeded or not shown else (
            "The distances were not measured again: the panel of the tool says why. The result is the one from before, "
            "and your saved corrections are kept."))
        if succeeded and shown:
            self.open_line_review(folder)

    def _on_tool_visibility_changed(self, key: str, visible: bool):
        action = self.tool_actions.get(key)
        if action is not None:
            action.setChecked(bool(visible))

    def _tabify(self, dock):
        """Stack ``dock`` as a tab on a panel of the plugin already docked."""
        others = [d for d in [self.dock, *self.tool_docks.values()]
                  if d is not None and d is not dock]
        for other in reversed(others):
            try:
                if not other.isFloating():
                    self.iface.mainWindow().tabifyDockWidget(other, dock)
                    return
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)

    # ------------------------------------------------------------------
    # Dependency gating (isolated per-user virtual environment)
    # ------------------------------------------------------------------

    def _deps_ready(self) -> bool:
        """True iff the isolated venv has all packages ready (opens nothing).

        Logs every decision path so problems are diagnosable from the
        QGIS Log panel (filter on the "Aerial LiDAR Classifier" tag).
        """
        if self._deps_available:
            return True
        try:
            from .utils.venv_manager import (
                ensure_venv_packages_available,
                get_venv_status,
            )
            is_ready, status_msg = get_venv_status()
            log_info(
                f"Dependency check: get_venv_status -> "
                f"ready={is_ready} msg={status_msg}"
            )
            self._deps_status_msg = status_msg
            if is_ready:
                ok = ensure_venv_packages_available()
                log_info(
                    f"Dependency check: ensure_venv_packages_available "
                    f"returned {ok}"
                )
                if ok:
                    self._deps_available = True
                    # If a stale setup dock from a previous session is
                    # still hanging around, dispose of it now.
                    self._close_deps_dock()
                    return True
        except Exception as exc:
            log_warning(
                f"Dependency check raised an exception: {exc}. "
                "Falling back to the Setup dock."
            )
        return False

    def _ensure_dependencies(self) -> bool:
        """True iff the environment is ready; opens the Setup dock otherwise."""
        if self._deps_ready():
            return True
        status_msg = self._deps_status_msg

        log_info("Dependency check: opening the Setup dock.")
        self._show_deps_dock()
        try:
            from .utils.venv_manager import venv_completion_pending
            if self._deps_dock is not None and venv_completion_pending():
                # Nothing to rebuild: the dock offers to add the missing
                # packages to the existing environment.
                self._deps_dock.show_completion_ui(status_msg)
        except Exception as exc:
            log_warning(f"Could not check for a pending completion: {exc}")
        return False

    def _close_deps_dock(self) -> None:
        """Tear down the setup dock (no-op if not open)."""
        if self._deps_dock is None:
            return
        try:
            self.iface.removeDockWidget(self._deps_dock)
            self._deps_dock.deleteLater()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        self._deps_dock = None

    def _repair_dependencies(self) -> None:
        """Open the Setup dock; when only packages are missing (or an
        earlier spconv attempt failed), it offers to add them in place."""
        self._show_deps_dock()
        try:
            from .utils.venv_manager import completion_status_message, venv_completion_pending
            if self._deps_dock is not None and venv_completion_pending():
                self._deps_dock.show_completion_ui(completion_status_message())
        except Exception as exc:
            log_warning(f"Could not check for a pending completion: {exc}")

    def _show_deps_dock(self) -> None:
        """Create and show the setup dock (idempotent)."""
        if self._deps_dock is not None:
            self._deps_dock.show()
            self._deps_dock.raise_()
            return

        from .dialogs.deps_install_dialog import DepsInstallDockWidget

        self._deps_dock = DepsInstallDockWidget(self.iface.mainWindow())
        self._deps_dock.install_requested.connect(self._on_install_requested)
        self._deps_dock.cancel_requested.connect(self._on_cancel_install)
        self.iface.addDockWidget(
            Qt.DockWidgetArea.RightDockWidgetArea, self._deps_dock
        )
        self._deps_dock.show()
        self._deps_dock.raise_()

    def _on_install_requested(self) -> None:
        """Kick off the background install worker."""
        if self._deps_worker and self._deps_worker.isRunning():
            return

        from .utils.venv_manager import detect_nvidia_gpu
        from .workers.deps_install_worker import DepsInstallWorker

        has_gpu, _ = detect_nvidia_gpu()
        from .utils.thread_lifetime import retain_thread
        self._deps_worker = retain_thread(DepsInstallWorker(
            cuda_enabled=has_gpu and not self._deps_dock.cpu_only.isChecked()))
        self._deps_worker.progress.connect(self._on_install_progress)
        self._deps_worker.completed.connect(self._on_install_finished)
        self._deps_worker.licence_ended.connect(self._on_licence_ended_in_setup)
        if self._deps_dock:
            self._deps_dock.show_progress_ui()
        self._deps_worker.start()

    def _on_licence_ended_in_setup(self, message: str) -> None:
        """A key ended while Setup fetched its model (a refund, for instance):
        said in the QGIS message bar, where it stays until closed, because the
        Setup panel closes when Setup succeeds. The buttons, the menu and the
        panel lock by themselves (utils.licence tells the plugin)."""
        log_warning(message)
        try:
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME, message, level=Qgis.MessageLevel.Warning, duration=0)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    def _on_install_progress(self, percent: int, message: str) -> None:
        if self._deps_dock:
            self._deps_dock.set_progress(percent, message)

    def _on_install_finished(self, success: bool, message: str) -> None:
        log_info(f"Install finished: success={success} - {message}")

        if self._deps_dock:
            self._deps_dock.show_complete_ui(success, message)

        if not success:
            # Leave the setup dock visible with the failure message so
            # the user can read it and click 'Reinstall' if they want.
            return

        # Make the venv site-packages importable, then open the main dock.
        # If anything goes wrong here we still close the setup dock and
        # let the user re-toggle; the next click will re-evaluate the
        # state and either open the main dock or re-open setup.
        try:
            from .utils.venv_manager import ensure_venv_packages_available
            ok = ensure_venv_packages_available()
            if not ok:
                log_warning(
                    "ensure_venv_packages_available returned False - "
                    "venv site-packages could not be located"
                )
                return
            self._deps_available = True
        except Exception as exc:
            log_warning(f"Could not load venv packages: {exc}")
            return

        # Success path: dispose of the setup dock and open what the user
        # asked for before Setup (the classification panel by default).
        self._close_deps_dock()
        _kind, key = self._pending_open or ("classifier", None)
        self._pending_open = None
        # Shown, not toggled: a Repair started with the panel in front must
        # not end with the panel hidden.
        self._show_classifier(key)

    def _on_cancel_install(self) -> None:
        if self._deps_worker and self._deps_worker.isRunning():
            self._deps_worker.cancel()
        if self._deps_dock:
            self._deps_dock.show_install_ui()

    # ------------------------------------------------------------------

    def _create_dock_if_needed(self):
        if self.dock is not None:
            return
        from .gui.main_panel import ClassifierDockWidget
        self.dock = ClassifierDockWidget(self.iface, self.iface.mainWindow())
        self.dock.visibilityChanged.connect(self._on_dock_visibility_changed)
        self.dock.classifier_changed.connect(self._sync_actions)
        self.dock.licence_requested.connect(
            lambda: self.open_licence_dialog(self.dock.classifier_id))
        self.dock.lock_changed.connect(self.refresh_locks)
        self.iface.addDockWidget(
            Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self._tabify(self.dock)

    def _on_dock_visibility_changed(self, visible: bool):
        # Also emitted when another tab of the dock area comes in front.
        self._dock_in_front = bool(visible)
        self._sync_actions()

    # ------------------------------------------------------------------
    # Secondary actions
    # ------------------------------------------------------------------

    def clear_gpu_memory(self):
        """Release cached GPU memory (no-op on CPU-only installs)."""
        try:
            # Make the venv packages importable into QGIS Python first.
            from .utils.venv_manager import ensure_venv_packages_available
            ensure_venv_packages_available()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                self.iface.messageBar().pushMessage(
                    PLUGIN_NAME, tr("GPU memory cache cleared."),
                    level=Qgis.MessageLevel.Success, duration=4,
                )
                log_info("GPU memory cache cleared via menu action.")
            else:
                self.iface.messageBar().pushMessage(
                    PLUGIN_NAME, tr("No CUDA GPU detected."),
                    level=Qgis.MessageLevel.Info, duration=4,
                )
        except Exception as exc:
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                tr("Could not clear GPU memory: {err}").format(err=exc),
                level=Qgis.MessageLevel.Warning, duration=6,
            )

    def _open_docs(self):
        webbrowser.open(DOCS_URL)

    def _show_about(self):
        from .dialogs.about_dialog import AboutDialog
        AboutDialog(self.iface.mainWindow()).exec()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _add_separator(self, toolbar: bool = False) -> QAction:
        """A separator in the plugin menu (and in the toolbar on request)."""
        separator = QAction(self.iface.mainWindow())
        separator.setSeparator(True)
        self.iface.addPluginToMenu(MENU_LABEL, separator)
        if toolbar and self.toolbar:
            self.toolbar.addAction(separator)
        self.actions.append(separator)
        return separator

    def _add_action(
        self,
        icon: QIcon,
        text: str,
        callback,
        *,
        checkable: bool = False,
        add_to_toolbar: bool = False,
        tooltip: str = None,
    ) -> QAction:
        action = QAction(icon, text, self.iface.mainWindow())
        action.setCheckable(checkable)
        action.triggered.connect(callback)
        if tooltip:
            # Name in bold, then the sentence: rich text wraps in the tooltip.
            import html as _html
            action.setToolTip(f"<b>{_html.escape(text)}</b><br>{_html.escape(tooltip)}")
            action.setStatusTip(tooltip)
        # macOS: keep the action under the plugin menu (do not auto-route
        # to the application menu).
        try:
            action.setMenuRole(QAction.MenuRole.NoRole)
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        if add_to_toolbar and self.toolbar:
            self.toolbar.addAction(action)
        self.actions.append(action)
        return action
