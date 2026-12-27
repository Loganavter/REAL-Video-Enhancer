from src.constants import CUSTOM_MODELS_PATH, IS_STEAM, MODELS_PATH, CWD,  IS_INSTALLED, TEMP_DOWNLOAD_PATH, USE_LOCAL_BACKEND, PLATFORM
import os
try: 
    os.makedirs(CWD) if not os.path.exists(CWD) else None
    # os.chdir(CWD) # need to actually chdir into the directory to have everything run correctly
except:
    pass
import sys
import os
import time
os.environ["PYTHONNOUSERSITE"] = "1" # Prevents python from installing packages in user site
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP"] = "0"
os.environ["PYTHON_JIT"] = "1" # enable python's experimental JIT for better performance in python 3.13
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QStackedWidget, 
    QApplication,
    QMainWindow,
    QFileDialog,

)
from PySide6.QtGui import QIcon

from PySide6 import QtSvg  # Import the QtSvg module so svg icons can be used on windows
from src.version import version
from src.ui.model_catalogue import getModels, getModelDisplayName
from src.media.video_probe import hdr_mode_wanted, source_bit_depth

# other imports
from src.Util import (
    getOSInfo,
    getRAMAmount,
    getCPUInfo,
    FileHandler,
    log,
    createDirectory
)

createDirectory(os.path.join(CWD, "python"))
createDirectory(os.path.join(CWD, "bin"))


from src.ui.downloads import UiDownloadModel as DownloadModel
from src.integrations.DownloadDeps import Python
from src.ui.tabs.ProcessTab import ProcessTab
from src.ui.tabs.DownloadTab import DownloadTab
from src.ui.tabs.SettingsTab import SettingsTab, Settings
from src.app import single_instance
from src.app import startup as startup_io
# The output path's one owner: the string the field shows, the string a render writes to, and the directory fallback
# (`src/core/output_path.py` holds the rules; this module only wires them to widgets and to the settings file).
from src.core import output_path as output_path_io
from src.ui.pages.stage_cards import keep_stage_cards_operable
from src.app import models as model_io
from src.ui.tabs.HomeTab import HomeTab
from src.Backendhandler import BackendHandler
from src.ui.backend_probe import show_fatal_backend_error
# No page animation handler: page switches and window startup paint directly.
from src.ui.dialogs.QTcustom import RegularQTPopup, NotificationOverlay, TextOutputPopup
from src.render.RenderQueue import RenderQueue, RenderOptions, batch_add_message
from src.media.VideoInfo import VideoLoader

svg = (
    QtSvg.QSvgRenderer()
)  # utilize the imported QtSvg module to render svg icons on windows

#: Single-instance refusal pack keys (resolved via `i18n.tr`, plain English fallback if i18n cannot load).
_INSTANCE_RUNNING_TEXT = "ui.background.main_window.instance_running_text"
_INSTANCE_RUNNING_HEADING = "ui.background.main_window.instance_running_heading"
_INSTANCE_RUNNING_TEXT_FALLBACK = (
    "Another instance of REAL Video Enhancer is already running.\n\n"
    "Use --allow-multiple (or --unlock) to start another copy."
)
_INSTANCE_RUNNING_HEADING_FALLBACK = "Instance Running"


class MainWindow(QMainWindow):
    """Main window class for the REAL Video Enhancer application.

    This class extends QMainWindow; the interface itself is assembled by `src/ui/shell/window.py` (W3 of
    plan-rve-ui-on-toolkit: pages are code modules, the Designer file is gone).
    It sets up the user interface, connects buttons to switch menus, and handles various functionalities such as rendering, file selection, and backend setup.

    Attributes:
        homeDir (str): The home directory path.
        interpolateTimes (int): The number of times to interpolate frames.
        upscaleTimes (int): The number of times to upscale frames.
        pipeInFrames (None): Placeholder for input frames.
        latestPreviewImage (None): Placeholder for the latest preview image.
        aspect_ratio (float): The aspect ratio of the window.

    Methods:
        __init__(): Initializes the MainWindow class.
        QButtonConnect(): Connects buttons to switch menus.
        setupBackendDeps(): Sets up the backend dependencies.
        switchToHomePage(): Switches to the home page.
        switchToProcessingPage(): Switches to the processing page.
        switchToSettingsPage(): Switches to the settings page.
        switchToDownloadPage(): Switches to the download page.
        recursivlyCheckIfDepsOnFirstInstallToMakeSureUserHasInstalledAtLeastOneBackend(): Recursively checks if at least one backend is installed.
        startRender(): Starts the rendering process.
        disableProcessPage(): Disables the process page.
        enableProcessPage(): Enables the process page.
        getAvailableBackends(): Retrieves the available backends.
        openInputFile(): Opens an input video file.
        openOutputFolder(): Opens an output folder.
        killRenderProcess(): Terminates the render process.
        closeEvent(event): Handles the close event of the main window."""

    def paintEvent(self, event):
        """Fill the window's own rect, so the surface can be declared opaque.

        `MainWindowShell` sets `WA_OpaquePaintEvent`, which tells Qt (and through it the compositor) that every pixel of
        this window is painted by the app. That claim has to hold: every page and panel inside is
        `WA_TranslucentBackground`, so a widget that paints nothing shows whatever is under it - and without this fill
        the "under it" was the other windows on the desktop (user's terminal seen through the preview pane,
        2026-11-22).
        """
        from PySide6.QtGui import QPainter

        backdrop = getattr(self, "_backdrop_colour", None)
        if backdrop is None or os.environ.get("RVE_UI_NO_BACKDROP_PAINT"):
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), backdrop)

    def __init__(self, file_to_open=None):
        super().__init__()

        # Promote the top-level's backingstore to an RHI-capable surface BEFORE any real QRhiWidget exists. Qt does
        # that lazily, and on a real Wayland session the promotion races the preview pane's first paint: Qt prints
        # `QRhiWidget: No QRhi` and emits renderFailed (the sibling app measured the same race; Telegram's lib_ui fixes it
        # with `GL::EnsureWindowRhi`). This is that fix, ported in src/ui/shell/rhi_surface.py.
        from src.ui.shell.rhi_surface import install_rhi_primer

        install_rhi_primer(self)

        # set up base variables
        self.homeDir = os.path.expanduser("~")
        self.pipeInFrames = None
        self.latestPreviewImage = None
        self.videoWidth = None
        self.videoHeight = None
        self.isVideoLoaded = False
        self.anyBackendsInstalled = True
        self.videoLength = 1
        self.batchVideos = []
        #: `path -> probe record` from `src/ui/tasks/batch_probe.py`. The queue add reads this instead of launching a
        #: `--print_video_info` interpreter per file a second time.
        self.batchInfo = {}
        self._batchProbe = None
        #: Folder files the probe refused (`valid: false` or a backend error), by path. The add reports them BY NAME:
        #: a folder of 12 that queues 9 is only a shortfall if the person can see which three (defect 11, 2026-12-08).
        self.batchSkipped = []
        #: An "Add to queue" press that landed while the folder read was still filling `batchVideos`. The read's
        #: `on_done` runs the add for the WHOLE folder instead of letting the press queue the part that had landed
        #: (defect 11, 2026-12-08).
        self._batchAddPending = False
        #: The single-file probe (`_probeInputFile`): the loader it produced, the path it answered for, and the path
        #: being read right now. The settings tab reads the loader instead of starting a second backend for the same
        #: file, and treats a pending path as "nothing to learn yet" rather than "no input".
        self.videoProbe = None
        self.videoProbePath = None
        self.videoProbePending = None
        self._inputProbe = None
        self._inputProbeGeneration = 0


        settings = Settings()
        self.settings = settings
        from src.ui.text import i18n


        log(str(os.environ))
        # setup application
        startup_io.prepare_temp_directory(TEMP_DOWNLOAD_PATH, FileHandler.createDirectory)

        # Assemble the interface: the shell builds the chrome and the five nav pages and hands back ONE object,
        # `self.page_handles` (`src/ui/pages/handles.py`). Every page widget this class touches is a required field on
        # it, reached as `self.page_handles.<group>.<name>` - the window copies no page attribute onto itself.
        start_time = time.time()
        from src.ui.theme import toolkit_boot
        toolkit_boot.ensure()               # the pages import toolkit widgets: make that dependency explicit here
        from src.ui.shell.window import MainWindowShell
        self.shell = MainWindowShell()
        self.shell.build(self)
        end_time = time.time()
        log("Setup ui time: " + str(end_time - start_time))
        # P0 of plan-rve-ui-on-toolkit: put toolkit widgets into the live window and look at the result.
        # Off by default; RVE_TOOLKIT_SPIKE=1 is a measurement, not a migration.
        try:
            from src.ui.capture import capture_server
            from src.ui.devtools import layout_dump
            from src.ui.devtools import page_capture
            if capture_server.enabled():
                # Long-lived: boot once, answer snapshot requests from disk (harness/scripts/ui_live.py drives it).
                capture_server.install(self)
            elif page_capture.enabled():
                # The capture walker writes the layout dump too when one was asked for (one walk, both artefacts).
                page_capture.install(self)
            elif layout_dump.enabled():
                layout_dump.install(self)
        except Exception as _cap_exc:
            log(f"page capture failed: {_cap_exc}")
        # The toolkit's UI inspector, opt-in (`RVE_UI_INSPECTOR=1`): the tool window plus Shift+click selection. It
        # installs an application-wide event filter, so it is a development instrument, not a default.
        try:
            from src.ui.devtools import ui_inspector

            if ui_inspector.enabled():
                ui_inspector.install(self)
                log("ui inspector: armed (Shift+click a widget; Ctrl+Shift+I raises the tool window)")
        except Exception as _inspector_exc:
            log(f"ui inspector failed: {_inspector_exc}")
        # Debug keys for "there is a rectangle on my screen": Ctrl+Shift+R repaints the window, Ctrl+Shift+H hides the
        # widget under the cursor and logs its chain, Ctrl+Shift+D writes a layout audit (clipped children, stale stacked
        # pages), Ctrl+Shift+P probes the pixel under the cursor (what it renders vs what the screen shows). Armed
        # always: a tool the user has to remember an env var for is a tool that silently answers nothing.
        try:
            from src.ui.devtools import debug_keys

            if debug_keys.enabled():
                debug_keys.install(self)
                log("debug keys: Ctrl+Shift+R repaint | H hide under cursor | D layout audit | P pixel probe")
            debug_keys.force_composite(self)
            from src.ui.devtools import bisect

            bisect.apply_mode(self)
        except Exception as _debug_keys_exc:
            log(f"debug keys failed: {_debug_keys_exc}")
        # The arrow-navigation readout: Ctrl+Shift+M toggles a click-through HUD that says what each key did
        # (`Down  Button#x -> ComboBox#y  [page-proc 11]  OFF-SCREEN(window)`), and the same lines go to the app log.
        # Armed always, like the debug keys: a diagnosis tool behind an env var silently answers nothing.
        try:
            from src.ui.devtools import nav_debug

            if nav_debug.install(self) is not None:
                # The message is built in the module (and tested there): the first version built it inline, called
                # `log_file()` unqualified, raised NameError and logged "nav debug failed" while the readout WAS installed.
                log(nav_debug.install_message())
        except Exception as _nav_debug_exc:
            log(f"nav debug failed: {_nav_debug_exc}")
        # The v2 runtime swap (`toolkit_swap.py`, `toolkit_spike.py`) is gone with W3: pages are built by their own
        # modules now, so a migration is an edit in a page module, not a splice into a live Designer tree.
        #self.page_handles.proc.VideoPreview.setVisible(False)

        # remove false hope
        self.page_handles.download.directMLBackendInstallerContainer.setVisible(False)

        start_time = time.time()
        backendHandler = BackendHandler(self, self.settings, fatal_error=show_fatal_backend_error)
        end_time = time.time()
        log("Backend handler time: " + str(end_time - start_time))

        start_time = time.time()
        self.renderQueue = RenderQueue()
        end_time = time.time()
        log("Render queue time: " + str(end_time - start_time))

        start_time = time.time()
        if not IS_INSTALLED:
            startup_io.download_missing_dependencies()
        end_time = time.time()
        log("Dependency download time: " + str(end_time - start_time))
        
        # The version probes spawn two subprocesses; do them once the window is up instead of delaying it.
        QTimer.singleShot(1000, self, self._check_dependency_updates)

        start_time = time.time()
        self.backends, self.fullOutput = startup_io.available_backends(backendHandler)
        end_time = time.time()
        

        # set default home page
        self.page_handles.menu.pages.show("home")

        self.anyBackendsInstalled = len(self.backends) > 0
        if not self.anyBackendsInstalled:
            from src.ui.dialogs.toolkit_dialogs import confirm

            automaticInstall = confirm(
                self,
                i18n.translate("ui.background.main_window.simple_install_question"),
            )
            if automaticInstall:
                self.downloadTab = DownloadTab(parent=self, backends=self.backends, skip_info_popup=True)
                self.downloadTab.installRecommended()
                self.backends, self.fullOutput = startup_io.available_backends(backendHandler)
                self.anyBackendsInstalled = len(self.backends) > 0
            else:
                self.page_handles.menu.processBtn.setEnabled(False) # disable process button if no backends are available
                self.page_handles.menu.pages.show("download")
                self.page_handles.menu.homeBtn.setChecked(False)
                self.page_handles.menu.downloadBtn.setChecked(True)
                self.page_handles.menu.processBtn.setToolTip(
                    i18n.translate("ui.background.main_window.backend_required_tooltip")
                )
                self.page_handles.menu.processBtn.setToolTipDuration(0)



        
        icon_path = ":/icons/icons/logo-v2.svg"
        self.setWindowIcon(QIcon(icon_path))
        QApplication.setWindowIcon(QIcon(icon_path))
        self.setWindowTitle("REAL Video Enhancer")
        # Under the toolkit theme this call is the one that put the window subtree back on Fusion's default palette
        # after the theme had already applied RVE's (measured: unmigrated pages shifted, `mainwindow` palette != app
        # palette). The stock build keeps it - that is the look being reproduced.
        try:
            from src.ui.theme import toolkit_theme as _toolkit_theme
            _theme_owns_look = _toolkit_theme.enabled()
        except Exception:
            _theme_owns_look = False
        if not _theme_owns_look:
            self.setPalette(QApplication.style().standardPalette())
        # NO `setMinimumSize` HERE. The shell's own `window_minimum_size()` (design px, `src/ui/shell/window.py:100`) is
        # the ONE writer of the floor and it runs at the end of `build()`; this call used to run AFTER it and silently
        # overrode the shell's 1050x700 with a 950x600 that nothing else knew about - the second writer the sibling app
        # recon (2026-12-07) names as the gap. The window's floor is design-space on purpose (a scaled floor can exceed
        # a laptop screen and lock the window), so the shell must be the only one stating it.

        self.aspect_ratio = self.width() / self.height()

        self.QConnect()
        # set up tabs
        self.page_handles.general.backendComboBox.addItems(self.backends)
        self._home_report_inputs = {
            "os_info": getOSInfo(),
            "cpu_info": getCPUInfo(),
            "ram_info": getRAMAmount(),
            "app_version": version,
            "python_version": Python().get_version(),
            "local_backend": USE_LOCAL_BACKEND,
            "working_directory": CWD,
        }
        printOut = self._home_report_text()
        self.page_handles.home.systemInfoText.setText(printOut)
        self.shell.homePage_page.set_system_info_provider(self._home_report_text)
        log(printOut)

        # process the output
        report = startup_io.parse_backend_report(self.fullOutput)
        halfPrecisionSupport = report.half_precision
        ncnn_gpu_count = report.ncnn_gpu_count
        pytorch_gpu_count = report.pytorch_gpu_count

        if self.anyBackendsInstalled:
            self.processTab = ProcessTab(
                parent=self,
                settings=settings,
            )
        self.homeTab = HomeTab(parent=self)
        self.downloadTab = DownloadTab(
            parent=self,
            backends=self.backends,
            on_dependencies_changed=self.refresh_dependency_state,
        )
        self.settingsTab = SettingsTab(
            parent=self,
            halfPrecisionSupport=halfPrecisionSupport,
            ncnn_gpu_count=ncnn_gpu_count,
            pytorch_gpu_count=pytorch_gpu_count,
        )
        # The container is part of the derived file NAME (`<name>_<tags>_<fps>fps_<wxh>.<container>`, `output_path.derive`),
        # so choosing another one re-derives the name like every other option that enters it. The Encoder row's own
        # handler only writes the setting; without this line the field kept `.mkv` after the user picked `.mp4`
        # (measured 2026-12-02). Connected after the tab, whose handler
        # writes the setting, so the derivation reads the value the user just chose.
        self.page_handles.encoder.video_container.currentIndexChanged.connect(self.updateVideoGUIDetails)
        self.downloadTab.hideUninstallButtons()
        self.downloadTab.showUninstallButton(self.backends)

        # No startup fade: the window used to get a QGraphicsOpacityEffect here, BEFORE it was shown. The animation
        # only advances while an event loop runs, and `show()`/`app.exec()` come later - so the first frames were
        # rendered through an offscreen opacity surface that had not been painted yet: a dark window until the first
        # input (user report 2026-11-22). A window effect is worse than no animation: it changes how EVERYTHING below
        # is painted. Page switches are instant for the same reason (see the switchTo* methods).
        # No startup fade handler is constructed for the same reason.

        if not self.anyBackendsInstalled:
            RegularQTPopup(
                i18n.translate(
                    "ui.background.main_window.welcome_no_backend"
                )
            )

        # these additions are not ready for stable rve just yet.
        #self.page_handles.general.denoiseContainer.setVisible(False)
        self.page_handles.general.deblurContainer.setVisible(False)
        #self.denoiseCheckBoxContainer.setVisible(False)
        self.page_handles.general.deblurCheckBoxContainer.setVisible(False)

        #player = QMediaPlayer()
        #player.setSource(QUrl.fromLocalFile(r"C:\Users\tntwi\Downloads\CodeGeass-OP3.webm"))
        #player.setVideoOutput(self.page_handles.proc.VideoPreview)
        #self.page_handles.proc.VideoPreview.show()
        #self.playbutton.clicked.connect(lambda: player.play())
        if (file_to_open is not None and os.path.isfile(file_to_open) and len(self.backends) > 0):
            self.loadVideo(file_to_open)
            self.switchToProcessingPage()
            self.settings.writeSetting("last_input_folder_location", str(os.path.dirname(file_to_open)))

        # The one navigation graph is installed here, after the shell and all five pages exist. main() calls
        # install() too (idempotent); this is what makes the live harness — which builds MainWindow directly
        # instead of running main() — walk the same rail as the shipped app.
        try:
            from src.ui.navigation.app_navigation import install as _install_app_navigation
            _install_app_navigation(self)
        except Exception as _nav_exc:
            log(f"[nav] graph install failed: {_nav_exc}")

    def _switch_page(self, page_name):
        """Hand a page change to the shell's one navigation graph.

        The graph unregisters the page being left, registers the new one and moves focus to its first row,
        unless the switch came from the rail (then the rail button keeps focus).  A failure here must not take
        the page switch itself down — showing the page is the primary job of these slots.
        """
        try:
            from src.ui.navigation.app_navigation import install
            nav = install(self)
            if nav is not None and nav.switch_page(page_name) is not None:
                return
        except Exception as _nav_exc:
            log(f"[nav] page switch to {page_name} failed: {_nav_exc}")
        # A missing/broken graph must not lose the page itself: showing it is the slot's primary job.
        self.page_handles.menu.pages.show(page_name)

    def _home_report_text(self, language: str | None = None) -> str:
        """Rebuild the Home System Information document from the stored backend facts in `language`."""
        from src.ui.text import i18n
        from src.app import startup as startup_io

        pack_keys = startup_io.REPORT_PACK_KEYS

        def tr(text: str) -> str:
            key = pack_keys.get(text, text)
            return i18n.translator(key, language) if language is not None else i18n.tr(key)

        def trf(template: str, **fields) -> str:
            return tr(template).format(**fields)

        inputs = getattr(self, "_home_report_inputs", None) or {}
        if not inputs:
            return ""
        kwargs = dict(inputs)
        kwargs["backend_output"] = getattr(self, "fullOutput", "")
        return startup_io.format_system_report(**kwargs, tr=tr, trf=trf)

    def refresh_dependency_state(self) -> None:
        """Re-probe the backends and update every dependent surface in-place after an install/uninstall.

        Backend work runs in a fresh subprocess per render, so installing or removing PyTorch, TensorRT
        or NCNN never needed an app restart - only the window's stale copies (backend list, Home report,
        Download-page icons, Settings rows, Process tab) had to be refreshed. Renders are still spawned
        by RenderJob with the same interpreter, so they pick up the new packages on the next run.
        """
        from src.ui.text import i18n

        handler = BackendHandler(self, self.settings, fatal_error=show_fatal_backend_error)
        backends, full_output = startup_io.available_backends(handler)
        self.backends = list(backends)
        self.fullOutput = full_output
        self.anyBackendsInstalled = bool(self.backends)

        download_tab = getattr(self, "downloadTab", None)
        if download_tab is not None and hasattr(download_tab, "apply_backends"):
            download_tab.apply_backends(self.backends)

        try:
            report_text = self._home_report_text()
            if report_text:
                self.page_handles.home.systemInfoText.setText(report_text)
        except Exception as exc:  # noqa: BLE001 - the refresh must not undo the completed action
            log(f"home report refresh failed: {exc}")

        combo = self.page_handles.general.backendComboBox
        previous = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(self.backends)
        if previous in self.backends:
            combo.setCurrentText(previous)
        elif self.backends:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

        if self.backends and getattr(self, "processTab", None) is None:
            self.processTab = ProcessTab(parent=self, settings=self.settings)

        report = startup_io.parse_backend_report(self.fullOutput)
        settings_tab = getattr(self, "settingsTab", None)
        if settings_tab is not None and hasattr(settings_tab, "apply_backend_report"):
            try:
                settings_tab.apply_backend_report(
                    half_precision_support=report.half_precision,
                    pytorch_gpu_count=report.pytorch_gpu_count,
                    ncnn_gpu_count=report.ncnn_gpu_count,
                )
            except Exception as exc:  # noqa: BLE001
                log(f"settings refresh failed: {exc}")

        process_btn = self.page_handles.menu.processBtn
        process_btn.setEnabled(bool(self.backends))
        if self.backends:
            process_btn.setToolTip("")
        else:
            process_btn.setToolTip(i18n.translate("ui.background.main_window.backend_required_tooltip"))

        process_tab = getattr(self, "processTab", None)
        if process_tab is not None and self.backends:
            try:
                process_tab.populateModels(combo.currentText())
            except Exception as exc:  # noqa: BLE001
                log(f"process model refresh failed: {exc}")

    def QConnect(self):
        # connect buttons to switch menus
        self.page_handles.menu.homeBtn.clicked.connect(self.switchToHomePage)
        self.page_handles.menu.processBtn.clicked.connect(self.switchToProcessingPage)
        self.page_handles.menu.settingsBtn.clicked.connect(self.switchToSettingsPage)
        self.page_handles.menu.downloadBtn.clicked.connect(self.switchToDownloadPage)
        self.page_handles.proc.renderPreviewBtn.clicked.connect(self.renderPreview)
        self.page_handles.proc.VideoPreview.setVisible(False)
        self.page_handles.proc.RenderedPreviewControlsContainer.setVisible(False)
        # connect getting default output file

    def renderPreview(self):
        # The preview renders ONE job, but it used to delete the whole queue to get there - queued work vanished from a
        # button that says "preview" (owner: "items disappear without me deleting them", 2026-11-22). The queue is put
        # aside and restored when the preview finishes (`guiChangesOnRenderCompletion`).
        self._queue_after_preview = list(self.renderQueue.getQueue())
        self.renderQueue.clear()
        renderOptions = self.getCurrentRenderOptions()
        # `getCurrentRenderOptions()` answers `1` when it refuses (no video loaded, no model ticked) and has already
        # shown its own notification. Reading it as an object raised `AttributeError: 'int' object has no attribute
        # 'inputFile'` inside a slot - the button did nothing, the refusal never reached the user, and a control-channel
        # client saw "started" with no render (measured 2026-11-23: a preview job that finished in 0.9 s with no
        # output). One shape for the refusal, checked here.
        if not isinstance(renderOptions, RenderOptions):
            return
        renderOptions.outputPath = os.path.join(TEMP_DOWNLOAD_PATH, f"{os.path.basename(renderOptions.inputFile)}_preview.mkv")
        renderOptions.startTime = self.page_handles.proc.startTimeSpinBox.value()
        FileHandler().removeFile(renderOptions.outputPath)
        renderOptions.endTime = self.page_handles.proc.endTimeSpinBox.value()
        if renderOptions.endTime <= renderOptions.startTime:
            from src.ui.text import i18n

            NotificationOverlay(
                i18n.translate("ui.background.main_window.end_time_error"), self, timeout=1500
            )
            return


        renderOptions.isPreview = True
        self.renderQueue.add(renderOptions)
        self.startRender(self.renderQueue)


    def setButtonsUnchecked(self, buttonToIgnore):
        buttons = [
            self.page_handles.menu.homeBtn,
            self.page_handles.menu.processBtn,
            self.page_handles.menu.settingsBtn,
            self.page_handles.menu.downloadBtn,
        ]
        for button in buttons:
            if button != buttonToIgnore:
                button.setChecked(False)
            else:
                button.setChecked(True)

    # switch menus
    def switchToHomePage(self):
        self._switch_page("home")
        self.setButtonsUnchecked(self.page_handles.menu.homeBtn)

    def switchToProcessingPage(self):
        self._switch_page("proc")
        self.setButtonsUnchecked(self.page_handles.menu.processBtn)

    def switchToSettingsPage(self):
        self._switch_page("settings")
        self.setButtonsUnchecked(self.page_handles.menu.settingsBtn)

    def switchToDownloadPage(self):
        self._switch_page("download")
        self.setButtonsUnchecked(self.page_handles.menu.downloadBtn)

    def updateVideoGUIText(self):
        # No re-read of `settings.txt` here (removed 2026-12-10): the settings page holds its pending edit in the
        # widgets, so a file read cannot roll anything back, and the store is the one authority for applied values.
        # Inspected callers: `updateFFMpegCommand` (below the tab), `onEncoderCommandEdited`, and the render paths -
        # they read the store the app already owns; none of them needs the file re-read to see a fresh value.
        if self.isVideoLoaded:
            upscaleModelName = self.page_handles.general.upscaleModelComboBox.currentText()
            interpolateModelName = self.page_handles.general.interpolateModelComboBox.currentText()
            interpolateTimes = self.getInterpolationMultiplier(interpolateModelName)
            scale = self.getUpscaleModelScale(upscaleModelName)
            # The card reads the SAME plan the encoder line is built from (`src/media/encode_plan.py`), so the
            # two cannot disagree: it used to recompute the depth from the HDR flag and say `8 bit` next to
            # a command carrying `-pix_fmt yuv420p10le` (measured 2026-12-09).
            facts = getattr(self.settingsTab, "encode_facts", None)
            plan = getattr(self.settingsTab, "encode_plan", None)
            out_pix_fmt = (facts.pixel_format if facts and facts.known else
                           (plan.pixel_format if plan is not None else self.settingsTab.out_pixel_fmt))
            out_depth = (facts.bit_depth if facts and facts.known else
                         (plan.bit_depth if plan is not None else source_bit_depth(self.settingsTab.out_pixel_fmt)))
            out_hdr = facts.hdr if facts and facts.known else (plan.hdr if plan is not None else self.videoHDR)
            slo_mo = self.page_handles.general.sloMoModeCheckBox.isChecked()
            auto_hdr = self.settings.settings['auto_hdr_mode'] == 'True'
            # The pane owns the layout; this method owns the VALUES (and their formatting, unchanged). Keyed by the
            # catalogue names the pane lists in `INFO_LABELS`, each pair is (input, output).
            self.shell.procPage_page.generalSettings_page.set_video_info({
                "FPS:": (f"{round(self.videoFps, 0)}",
                         f"{round(self.videoFps, 0) if slo_mo else round(self.videoFps * interpolateTimes, 0)}"),
                "Resolution:": (f"{self.videoWidth}x{self.videoHeight}",
                                f"{self.videoWidth * scale}x{self.videoHeight * scale}"),
                "Frame Count:": (f"{self.videoFrameCount}",
                                 f"{int(round(self.videoFrameCount * interpolateTimes, 0))}"),
                "Encoder:": (f"{self.videoEncoder}", self.settingsTab.effective_encoder()),
                "Container:": (f"{self.videoContainer}", f"{self.settings.settings['video_container']}"),
                "Color Space:": (f"{self.colorSpace}", f"{self.colorSpace}"),
                "Pixel Format:": (f"{self.settingsTab.in_pix_fmt}", f"{out_pix_fmt}"),
                "Is HDR:": (f"{self.videoHDR}", f"{out_hdr if auto_hdr else 'False'}"),
                "Bit Depth:": (f"{self.videoBitDepth} bit", f"{out_depth} bit"),
            })

    def getInterpolationMultiplier(self, interpolateModelName):
        if interpolateModelName == "None" or not self.page_handles.general.interpolateCheckBox.isChecked():
            interpolateTimes = 1
        else:
            interpolateTimes = self.page_handles.general.interpolationMultiplierSpinBox.value()
        return interpolateTimes

    def getUpscaleModelScale(self, upscaleModelName):
        if upscaleModelName == "None" or upscaleModelName == "" or not self.page_handles.general.upscaleCheckBox.isChecked():
            scale = 1
        else:
            scale = int(self.page_handles.general.upscaleScaleSpinBox.value())
        return scale

    def _output_stages(self):
        """Every stage that can enter the file name, as `(switch, model combo)` in the order the name carries them.

        The order is the one file names have always had - interpolate, decompress, denoise, upscale - with Deblur
        inserted before Upscale: a configuration without deblur keeps byte-identical names, and Deblur, which the name
        never carried at all, joins the restoration tags instead of silently disappearing from them.
        """
        general = self.page_handles.general
        return (
            (general.interpolateCheckBox, general.interpolateModelComboBox),
            (general.decompressCheckBox, general.decompressModelComboBox),
            (general.denoiseCheckBox, general.denoiseModelComboBox),
            (general.deblurCheckBox, general.deblurModelComboBox),
            (general.upscaleCheckBox, general.upscaleModelComboBox),
        )

    def _active_stages(self):
        """The `(switch, combo)` pairs whose stage the render WILL run - the only stages a file name may advertise.

        `getCurrentRenderOptions` (:626 below) turns a stage off by its switch and hands the combo's text to the
        backend as the model, so a stage runs when its checkbox is checked AND the combo names a model: the "None" and
        "" entries are the combo's absence of a model (`ProcessTab.pipeline_facts.chosen` reads the same two), and a
        stage that does not run cannot be in the name.

        Visibility is NOT part of the test. The Deblur row's checkbox is hidden at startup (`deblurCheckBoxContainer`,
        :359) while its stage still runs if that checkbox is checked - the switch is the option, the row's visibility
        is only the layout's - and that and only that is the rule `_output_path_tags` follows.
        """
        return tuple(
            (switch, combo)
            for switch, combo in self._output_stages()
            if switch.isChecked() and str(combo.currentText() or "").strip() not in ("", "None")
        )

    def _output_path_tags(self):
        """`_<model display name>` for each stage the render will run (see `_active_stages`)."""
        return tuple(
            f"_{getModelDisplayName(combo.currentText())}" for _, combo in self._active_stages()
        )

    def _outputDerivation(self, outputDirectory, inputFile=None):
        """The values a default output path is derived from, read off the widgets.

        This is the WIRING (which combo, which spin box); the path arithmetic and the rule that decides whether the
        field may be touched at all live in `src/core/output_path.py`.
        """
        general = self.page_handles.general
        interpolateModelName = general.interpolateModelComboBox.currentText()
        interpolateTimes = (
            1 if general.sloMoModeCheckBox.isChecked()
            else self.getInterpolationMultiplier(interpolateModelName)
        )
        scale = self.getUpscaleModelScale(general.upscaleModelComboBox.currentText())
        return output_path_io.Derivation(
            input_file=general.inputFileText.text() if inputFile is None else inputFile,
            directory=outputDirectory,
            tags=self._output_path_tags(),
            container=self.settings.settings["video_container"],
            fps=round(interpolateTimes * self.videoFps, 0),
            width=scale * self.videoWidth,
            height=scale * self.videoHeight,
        )

    def derivedOutputFile(self, inputFile, outputDirectory):
        """The path `inputFile` would get in `outputDirectory` - no field write, no settings write.

        The queue's batch add needs one answer per file in the folder; the field shows the folder's own answer (the
        `{FILE_NAME}` placeholder), and asking this instead of `setDefaultOutputFile` keeps a user's path out of the
        loop - it used to hand every queued file the same output when the field carried one.
        """
        if not self.isVideoLoaded:
            return None
        return output_path_io.derive(self._outputDerivation(outputDirectory, inputFile=inputFile))

    def setDefaultOutputFile(self, inputFile, outputDirectory):
        """Derive the output path for `inputFile` in `outputDirectory` and show it unless it is this input's choice.

        Called from every option change (`updateVideoGUIDetails`). It is the one place an option change may reach the
        path field, and it never replaces a path the user chose FOR THIS INPUT (`src/core/output_path.py::apply_default`)
        - which was the user's report: the derived path used to overwrite the choice made in the previous session, and
        a path derived in a session with different stages outlived those stages.

        Returns the path the field now carries, or `None` when no video is loaded.
        """
        if not self.isVideoLoaded:
            return None
        general = self.page_handles.general
        # A path the user typed is a PENDING edit held by the field: an option change must not overwrite it with a
        # derived name before Apply has stored the choice (the field is the record until then).
        if getattr(getattr(self, "settingsTab", None), "output_path_owned", False):
            return general.outputFileText.text() or None
        derivation = self._outputDerivation(outputDirectory, inputFile=inputFile or None)
        # A hand-typed path cannot name its input (the field's `textEdited` handler sees text only), so the one call
        # site that knows both halves ties it here - before the guard asks, so a choice does not follow the next video.
        output_path_io.adopt_choice_input(
            self.settings, derivation.input_file, general.outputFileText.text()
        )
        return output_path_io.apply_default(general, derivation, self.settings)

    def updateVideoGUIDetails(self):
        # A stage checkbox says ONE thing: whether that stage runs in the processing. It does not decide what the user
        # can see or touch ((measured 2026-12-04).д. вообще
        # применяется в обработке, а не то будут ли контроллы показаны"). Every stage's settings stay visible and
        # enabled; the flag itself is read where the work is built - `getCurrentRenderOptions` nulls the model of an
        # unchecked stage, so an off stage renders nothing regardless of the values still sitting in its controls.
        keep_stage_cards_operable(self.page_handles)
        isUpscale = self.page_handles.general.upscaleCheckBox.isChecked()
        self.settings.readSettings()
        # The one call site for an option change. It shows a derived path only while the user has not chosen one; a
        # stored choice wins, and its directory is the one the fallback stops moving away from.
        self.setDefaultOutputFile(
            self.page_handles.general.inputFileText.text(),
            output_path_io.directory_for(
                self.page_handles.general.outputFileText.text(),
                self.settings.settings["output_folder_location"],
            ),
        )
        self.updateVideoGUIText()
        self.page_handles.proc.startTimeSpinBox.setMaximum(self.videoLength)
        self.page_handles.proc.endTimeSpinBox.setMaximum(self.videoLength)
        self.page_handles.proc.timeInVideoScrollBar.setMaximum(self.videoLength)
        if isUpscale and (self.page_handles.general.upscaleModelComboBox.currentText() != "" or self.page_handles.general.upscaleModelComboBox.currentText() != "None"):
            # The CEILING a model offers is the model's own scale, from the one reader that knows it (catalogue, or the
            # loader's measurement for a custom file). 0 = unknown, and then the field keeps its historical 4 - a limit
            # on a spin box, not a claim about what the model does.
            from src.ui.model_catalogue import model_facts

            chosen = self.page_handles.general.upscaleModelComboBox.currentText()
            backend_for_facts = self.page_handles.general.backendComboBox.currentText()
            facts = model_facts("upscale", chosen, backend_for_facts)
            max_scale = int(facts.scale) if facts is not None else 0
            self.page_handles.general.upscaleScaleSpinBox.setMaximum(max_scale if max_scale > 0 else 4)

    def getCurrentRenderOptions(self, input_file=None, output_path=None):
        from src.ui.text import i18n

        interpolate = self.page_handles.general.interpolateModelComboBox.currentText()
        upscale = self.page_handles.general.upscaleModelComboBox.currentText()
        deblur = self.page_handles.general.deblurModelComboBox.currentText()
        denoise = self.page_handles.general.denoiseModelComboBox.currentText()
        decompress = self.page_handles.general.decompressModelComboBox.currentText()
        scene_detect_method = self.page_handles.output.scene_change_detection_method.currentText()
        input_file = self.page_handles.general.inputFileText.text() if input_file is None else input_file
        output_path = self.page_handles.general.outputFileText.text() if output_path is None else output_path
        interpolateModelFile = None
        upscaleModelFile = None
        deblurModelFile = None
        denoiseModelFile = None
        decompressModelFile = None
        scene_detect_model_file = None
        if not self.page_handles.general.interpolateCheckBox.isChecked():
            interpolate = None
        if not self.page_handles.general.upscaleCheckBox.isChecked():
            upscale = None
        if not self.page_handles.general.deblurCheckBox.isChecked():
            deblur = None
        if not self.page_handles.general.denoiseCheckBox.isChecked():
            denoise = None
        if not self.page_handles.general.decompressCheckBox.isChecked():
            decompress = None
        if not self.isVideoLoaded:
            NotificationOverlay(i18n.translate("ui.background.main_window.video_not_loaded"), self, timeout=1500)
            return 1

        if not interpolate and not upscale and not deblur and not denoise and not decompress:
            NotificationOverlay(i18n.translate("ui.background.main_window.select_model"), self, timeout=1500)
            return 1

        backend = self.page_handles.general.backendComboBox.currentText()
        upscaleModelArch = "custom"
        # The FACTS a model states about itself (its own scale, its architecture) come from ONE reader, because the
        # number used to be a per-consumer guess: the catalogue wrote `4` for every custom entry and every reader
        # believed it. `model_facts` answers the catalogue's value or the loader's measurement (cached), and `0` when
        # nothing could measure it - every consumer below handles that zero instead of inventing a number.
        from src.ui.model_catalogue import model_facts

        if interpolate:
            interpolate_facts = model_facts("interpolate", interpolate, backend)
            interpolateModelFile = interpolate_facts.file
            interpolateDownloadFile = interpolate_facts.download

            if "sudo" in scene_detect_method:
                scene_facts = model_facts("scene", scene_detect_method, backend)
                scene_detect_model_file = scene_facts.file
                scene_detect_download_file = scene_facts.download
                if not model_io.ensure_models(
                    [(scene_detect_model_file, scene_detect_download_file)], DownloadModel
                ):
                    NotificationOverlay(
                        i18n.translate(
                            "ui.background.main_window.unable_download_scene_model"
                        ),
                        self,
                        timeout=1500,
                    )
                    return 1
            if not model_io.ensure_models(
                [(interpolateModelFile, interpolateDownloadFile)], DownloadModel
            ):
                NotificationOverlay(
                    i18n.translate(
                        "ui.background.main_window.unable_download_model"
                    ),
                    self,
                    timeout=1500,
                )
                return 1
        upscaleTimes = 1
        modelScale = 1
        if upscale:
            upscale_facts = model_facts("upscale", upscale, backend)
            upscaleModelFile = upscale_facts.file
            upscaleDownloadFile = upscale_facts.download
            # The model's OWN scale: the catalogue's statement, or what the loader measured. `0` = unknown, and the
            # override below is then simply the user's Upscale Scale - which is what the output is built from anyway.
            modelScale = int(upscale_facts.scale) if upscale_facts is not None else 0
            upscaleTimes = int(self.page_handles.general.upscaleScaleSpinBox.value())
            upscaleModelArch = upscale_facts.arch
            if upscaleModelArch != "custom":
                if not model_io.ensure_models(
                    [(upscaleModelFile, upscaleDownloadFile)], DownloadModel
                ):
                    NotificationOverlay(
                        i18n.translate(
                            "ui.background.main_window.unable_add_queue"
                        ),
                        self,
                        timeout=2500,
                    )
                    return 1
        if deblur:
            deblur_facts = model_facts("deblur", deblur, backend)
            deblurModelFile = deblur_facts.file
            deblurDownloadFile = deblur_facts.download
            if not model_io.ensure_models(
                [(deblurModelFile, deblurDownloadFile)], DownloadModel
            ):
                NotificationOverlay(
                    i18n.translate(
                        "ui.background.main_window.unable_add_queue"
                    ),
                    self,
                    timeout=2500,
                )
                return 1
        
        if denoise:
            denoise_facts = model_facts("denoise", denoise, backend)
            denoiseModelFile = denoise_facts.file
            denoiseDownloadFile = denoise_facts.download
            if not model_io.ensure_models(
                [(denoiseModelFile, denoiseDownloadFile)], DownloadModel
            ):
                NotificationOverlay(
                    i18n.translate(
                        "ui.background.main_window.unable_add_queue"
                    ),
                    self,
                    timeout=2500,
                )
                return 1
        if decompress:
            decompress_facts = model_facts("decompress", decompress, backend)
            decompressModelFile = decompress_facts.file
            decompressDownloadFile = decompress_facts.download
            if not model_io.ensure_models(
                [(decompressModelFile, decompressDownloadFile)], DownloadModel
            ):
                NotificationOverlay(
                    i18n.translate(
                        "ui.background.main_window.unable_add_queue"
                    ),
                    self,
                    timeout=2500,
                )
                return 1
        hdrmode = False
        """if "gmfss" in interpolateDownloadFile.lower():
            log("GMFSS model detected, enabling rgb48 proc to have correct colors.")
            hdrmode = True"""
        # The SIGNAL decides the HDR pipeline, the bit depth only the delivery: a 10-bit bt709 clip queued as HDR runs
        # the stage through a bt2020 pipe that the encoder converts back on the CPU (measured 2026-12-09: 14 vs 25 fps).
        if hdr_mode_wanted(self.settings.settings["auto_hdr_mode"], self.videoHDR, self.videoBitDepth):
            hdrmode = True
        return RenderOptions(
            inputFile=input_file,
            outputPath=output_path,
            videoWidth=self.videoWidth,
            videoHeight=self.videoHeight,
            videoFps=self.videoFps,
            tilingEnabled=self.page_handles.advanced.tilingCheckBox.isChecked(),
            tilesize=self.page_handles.advanced.tileSizeComboBox.currentText(),
            videoFrameCount=self.videoFrameCount,
            backend=self.page_handles.general.backendComboBox.currentText(),
            interpolateTimes=self.getInterpolationMultiplier(
                self.page_handles.general.interpolateModelComboBox.currentText()
            ),
            benchmarkMode=self.page_handles.advanced.benchmarkModeCheckBox.isChecked(),
            sloMoMode=self.page_handles.general.sloMoModeCheckBox.isChecked(),
            dyanmicScaleOpticalFlow=self.page_handles.advanced.dynamicScaledOpticalFlowCheckBox.isChecked(),
            ensemble=self.page_handles.advanced.ensembleCheckBox.isChecked(),
            modelScale=modelScale,
            upscaleModelArch=upscaleModelArch,
            upscaleModelFile=upscaleModelFile,
            deblurModelFile=deblurModelFile,
            denoiseModelFile=denoiseModelFile,
            decompressModelFile=decompressModelFile,
            interpolateModelFile=interpolateModelFile,
            sceneChangeModelFile=scene_detect_model_file,
            hdrMode=hdrmode,
            # `--override_upscale_scale` is the "run the model once, then resize to this multiplier" switch. When the
            # request IS the model's own scale there is nothing to override, and passing it anyway made the backend
            # resize every frame to the size it already had (a full 2880x2160 10-bit copy in and out). The backend
            # already falls back to the model's scale when this is None.
            overrideUpscaleScale=(upscaleTimes if upscaleTimes != modelScale else None),
            encoderCommand=self.page_handles.encoder.EncoderCommand.text(),
        )

    def _applyVideoInfo(self, info: dict) -> None:
        """The page's per-video fields, from a probe record (single file or a folder's batch)."""
        self.videoWidth = info.get("width", 0)
        self.videoHeight = info.get("height", 0)
        self.videoFps = info.get("fps", 0)
        self.videoLength = info.get("duration", 0)
        self.videoFrameCount = info.get("total_frames", 0)
        self.videoEncoder = info.get("codec", "")
        self.videoBitrate = info.get("bitrate", "")
        self.colorSpace = info.get("color_space", "")
        self.pixelFMT = info.get("pixel_format", "")
        self.videoHDR = info.get("is_hdr", False)
        self.videoBitDepth = info.get("bit_depth", None)

    #: How many files a folder add takes INLINE, in the click itself. A handful is a few milliseconds and reads as an
    #: instant answer (and keeps a synchronous caller - a test, the capture channel - seeing the rows it asked for);
    #: a real folder is sliced, one file per turn of the event loop (see `_batch_queue_steps`).
    BATCH_ADD_INLINE_FILES = 8

    def addToRenderQueue(self, ask_overwrite: bool = True):
        """Queue the current input; ``ask_overwrite=False`` hands the overwrite decision back to the caller.

        The person's button calls this with the default True and still gets the modal. A control verb runs on the GUI
        thread, where that modal would park every later request, so it calls with False: when the output path THIS
        method derives would be asked about, the path is RETURNED and nothing is queued or written. The derivation
        stays here (including the stale ``_(n)`` bump) - a second copy in the channel would answer about a different
        file than the one that would actually be asked about.
        """
        from src.ui.text import i18n

        if getattr(self, "_batchQueueSteps", None) is not None:
            # The second press cannot join a pass that is already running: rows are queued once, and a second walk over
            # the same folder would only find them as duplicates.
            NotificationOverlay(i18n.translate("ui.background.main_window.still_adding_folder"), self, timeout=1500)
            return
        if getattr(self, "videoProbePending", None):
            # The window keeps painting while the file is read, so the click is possible before the probe lands. The
            # numbers it would queue (width/height/fps) are still the previous file's - or empty.
            NotificationOverlay(i18n.translate("ui.background.main_window.still_reading_file"), self, timeout=1500)
            return
        self.settings.readSettings()
        input_file = self.page_handles.general.inputFileText.text()
        output_path = self.page_handles.general.outputFileText.text()

        if "{MULTIPLE_FILES}" in input_file.strip().replace(" ", ""):
            output_path = os.path.dirname(output_path)
            if self._batch_probe_reading():
                # The folder read fills `batchVideos` record by record. Pressing Add before it finished used to loop
                # over the PART that had landed and report it as the whole folder - the rest was silently missing,
                # with nothing naming it (defect 11, 2026-12-08). One press now defers to the read's `on_done`, which
                # runs this same add over every file; the notification says so, so the press is not a no-op.
                self._batchAddPending = True
                NotificationOverlay(
                    i18n.translate("ui.background.main_window.still_reading_folder"),
                    self,
                    timeout=2000,
                )
                return
            if not self.batchVideos:
                NotificationOverlay(i18n.translate("ui.background.main_window.no_videos_loaded"), self, timeout=2000)
                return
            # The pass is a GENERATOR (`_batch_queue_steps`): one file per `next()`. A folder of a hundred files
            # costs about 21 ms a file in row widgets alone (measured 2026-12-10: 300 files, 6.37 s, once the batch
            # write had replaced the per-file table rebuild), and running that inside the click painted nothing until
            # it ended - a full minute of frozen window. The work builds Qt widgets, so it cannot move to a worker;
            # it is SLICED instead, one file per turn of the event loop, and the window stays live between slices.
            self._batchAddBlockedPath = None
            steps = self._batch_queue_steps(list(self.batchVideos), output_path, ask_overwrite=ask_overwrite)
            if len(self.batchVideos) <= self.BATCH_ADD_INLINE_FILES:
                # Drain the generator here: a `return <path>` inside it lands in StopIteration.value, which a
                # bare `for` would drop. The rows are written only at the end, so an early return adds nothing.
                while True:
                    try:
                        next(steps)
                    except StopIteration as stop:
                        blocked = stop.value
                        break
                if blocked is not None:
                    return blocked
            else:
                self._start_batch_queue_steps(steps, len(self.batchVideos))
                blocked = getattr(self, "_batchAddBlockedPath", None)
                if blocked is not None:
                    self._batchAddBlockedPath = None
                    return blocked
            return

        # A value that is two paths glued (measured 2026-12-08: an input's path followed by an old output's path, with
        # no boundary a path reader can see) is not a path: neither its name nor its folder can be read off it, and a
        # row queued under it would write nowhere. Replace it with the derivation into the last export's folder BEFORE
        # the choice guard below asks anything about it.
        if output_path and not output_path_io.is_single_path(output_path):
            refreshed = self.setDefaultOutputFile(
                input_file, output_path_io.stored_directory(self.settings, self.homeDir)
            )
            output_path = refreshed or output_path

        # A path this app DERIVED that now exists is stale, not a choice: re-derive it, which is what bumps the
        # `_(n)` suffix past the files already on disk. Without this the field kept the name a previous run wrote, so
        # queueing the same job again asked "overwrite?" instead of picking the next free name ((measured 2026-11-28):
        # "почему он не умеет циферку в скобочках сам менять на незанятую"). A path the USER chose for THIS input is
        # never touched; one recorded for another input is stale by the same rule (`output_path.is_choice_for`).
        if output_path and not output_path_io.is_choice_for(self.settings, input_file) and os.path.isfile(output_path):
            refreshed = self.setDefaultOutputFile(
                input_file,
                output_path_io.directory_for(output_path, self.settings.settings["output_folder_location"]),
            )
            if refreshed:
                output_path = refreshed

        for renderOptions in self.renderQueue.getQueue():
            if output_path == renderOptions.outputPath:
                NotificationOverlay(i18n.translate("ui.background.main_window.output_file_in_queue"), self, timeout=1500)
                return

        renderOptions = self.getCurrentRenderOptions()
        if renderOptions == 1:
            return
        # The overwrite question belongs HERE, where the output path is decided - not when the render is started
        # (reported 2026-12-08: the notice arrived at start, when the answer could no longer change the path it was
        # about). The DECISION is the service's (`QueueService.add` answers `OverwriteRequired` from the page's own
        # predicate); the QUESTION stays here, because only the page may open a modal. A "No" adds nothing: no row,
        # no file, no write. A "Yes" is recorded on the row and the add is retried with `overwrite=True`.
        from src.ui.queue.service import OverwriteRequired, QueueService
        from src.ui.tabs.ProcessTab import OVERWRITE_QUESTION, would_ask_for_overwrite

        service = QueueService(self.renderQueue, exists=would_ask_for_overwrite, message=OVERWRITE_QUESTION)
        result = service.add(input_file, output_path, overwrite=False, renderable=renderOptions)
        if isinstance(result, OverwriteRequired):
            if not ask_overwrite:
                # A control verb asked us to decide instead of opening a modal: hand back the path we would
                # have asked about and change nothing - no row, no output file, no dialog. The caller refuses
                # with the dialog's own sentence. The person's button keeps the question (default True).
                return result.paths[0]
            if not self.processTab.askForOverwrite(result.paths[0]):
                return
            renderOptions.overwrite_approved = True
            result = service.add(input_file, output_path, overwrite=True, renderable=renderOptions)
        if isinstance(result, OverwriteRequired):   # pragma: no cover - overwrite=True cannot refuse
            return
        # alert user that item has been added to queue
        NotificationOverlay(
            i18n.trf("ui.background.main_window.added_to_queue", name=self.page_handles.general.inputFileText.text()),
            self,
            timeout=1500,
        )
        # The store no longer writes the table itself: `add` routes through the page's `QueueView` hook, and this
        # explicit call is the page's own refresh for the compact card (its mirror runs on the 100 ms tick, which
        # starts with a render: at idle a single-file add reached the tab's list and never the card - measured live
        # 2026-12-02). The batch path below carries the same call.
        self.processTab.refreshQueueRows()

    # -- the folder add, sliced ------------------------------------------------------------------------

    def _batch_queue_steps(self, videos, output_path, ask_overwrite: bool = True):
        """The folder add as a generator: one file per `next()`, the report on the last turn.

        Every decision this loop makes is the same one it made inside the click; what changed is only that it now
        YIELDS between files, so a pump can hand the event loop a turn and the window keeps painting.
        """
        added = 0
        #: Every file this folder add did NOT queue, by name: rows the queue already holds and files whose overwrite
        #: the person declined. The probe's refusals are NOT seeded here - they were never part of the batch the read
        #: reported as loaded, and mixing them in made the two messages disagree: "Loaded 120 videos" followed by
        #: "Added 119, skipped: <5 names>" reads as 119 + 5 = 124 out of 120 (measured 2026-12-10 on a folder of 124
        #: files, 4 of them unreadable). They are named in their own clause below.
        skipped: list[str] = []
        unread: list[str] = [os.path.basename(path) for path in self.batchSkipped]
        #: The rows this pass queued. They go into the model in ONE write at the end: `RenderQueue.add` rebuilds every
        #: row of the table for every name it takes (measured 2026-12-10: 300 files, 219.76 s, ~N^2/2 row builds),
        #: while a batch of 120 is meant to be instant.
        pending: list = []
        #: The output names already taken, read ONCE here and kept as the pass goes: the per-file "already in the
        #: queue" test used to copy and scan the whole queue for every file.
        queued_outputs = {item.outputPath for item in self.renderQueue.getQueue()}
        #: The inputs the queue already holds: the ONLY duplicate test. An output name can be taken by a DIFFERENT file,
        #: and that file still belongs in the queue under the next free name.
        queued_inputs = {item.inputFile for item in self.renderQueue.getQueue()}
        total = len(videos)
        #: The queue's command API: the batch lands through ONE `add_many`, and the service owns the write
        #: (the page has already asked per file, so every row in `pending` carries its answer).
        from src.ui.queue.service import QueueService
        from src.ui.tabs.ProcessTab import OVERWRITE_QUESTION, would_ask_for_overwrite

        service = QueueService(self.renderQueue, exists=would_ask_for_overwrite, message=OVERWRITE_QUESTION)

        def skip(path: str) -> None:
            name = os.path.basename(str(path or "").replace("\\", "/")).strip()
            if name and name not in skipped:
                skipped.append(name)

        for index, video in enumerate(videos):
            # The folder read already probed this file; asking again is what made a batch add feel like a freeze (one
            # backend interpreter per video on the GUI thread).
            info = self.batchInfo.get(video)
            if info:
                self._applyVideoInfo(info)
            else:
                videoHandler = VideoLoader(video)
                videoHandler.loadVideo()
                videoHandler.getData()
                self._applyVideoInfo({
                    "width": videoHandler.width, "height": videoHandler.height, "fps": videoHandler.fps,
                    "duration": videoHandler.duration, "total_frames": videoHandler.total_frames,
                    "codec": videoHandler.codec_str, "bitrate": videoHandler.bitrate,
                    "color_space": videoHandler.color_space, "pixel_format": videoHandler.pixel_format,
                    "is_hdr": videoHandler.is_hdr, "bit_depth": videoHandler.bit_depth,
                })

            # The per-file answer (no field write): a batch of N files must get N output names even when the field
            # carries one path the user chose.
            default_output_path = self.derivedOutputFile(video, output_path)

            # The SAME INPUT is not queued twice (a second press adds what is new - that is what "the batch stays
            # loaded" means), but a taken OUTPUT name is not a duplicate FILE: two different inputs can derive one name.
            # Dropping that one was a silent loss, and it is what produced "1 already in the queue" beside a queue that
            # stood empty (reported 2026-12-10) - the check compared output names, not files. The collision now gets the
            # next free `_(n)`, exactly like a name already on disk.
            if video in queued_inputs:
                skip(video)
                yield
                continue
            if default_output_path in queued_outputs:
                base, extension = os.path.splitext(default_output_path)
                candidate_index = 1
                candidate = f"{base}_({candidate_index}){extension}"
                while candidate in queued_outputs:
                    candidate_index += 1
                    candidate = f"{base}_({candidate_index}){extension}"
                default_output_path = candidate

            renderOptions = self.getCurrentRenderOptions(
                input_file=video,
                output_path=default_output_path,
            )
            if renderOptions == 1:
                # A whole-batch refusal (nothing loaded, no model ticked, a model that would not download): the refusal
                # said WHY, and the files this pass never reached are still a shortfall - they are named rather than
                # dropped after the rows already queued (defect 11, 2026-12-08).
                for unreached in videos[index:]:
                    skip(unreached)
                # The rows approved before the refusal are still the person's answer: they go in before the report, and
                # `added` already counts them.
                service.add_many(pending, overwrite=True)
                NotificationOverlay(
                    batch_add_message(added, total=total),
                    self, timeout=2500)
                self.processTab.refreshQueueRows()
                return
            # Same rule as the single add: the question is asked when the row is queued. A batch asks once per colliding
            # file and a "No" skips only that file - the derived `_(n)` name means collisions are the exception, not the
            # rule. The question is modal and runs its own event loop; the pump's re-entry guard is what keeps a second
            # slice out of it.
            if would_ask_for_overwrite(default_output_path):
                if not ask_overwrite:
                    # No modal from a control verb: stop the pass and hand the colliding path back. The rows
                    # are written at the end of this generator, so nothing is queued and no file is touched.
                    return default_output_path
                if not self.processTab.askForOverwrite(default_output_path):
                    skip(video)
                    yield
                    continue
                renderOptions.overwrite_approved = True
            pending.append(renderOptions)
            queued_outputs.add(renderOptions.outputPath)
            added += 1
            yield

        service.add_many(pending, overwrite=True)

        # The batch STAYS loaded: it used to be cleared right here, so a second "Add to queue" press did nothing at all
        # and read as "the list reset itself" (measured 2026-11-22). Pressing again now adds whatever is new and names
        # every file it left out, so a shortfall is never just a smaller number.
        NotificationOverlay(
            batch_add_message(added, total=total),
            self, timeout=2000)
        # The compact card is a VIEW of this model and the 100 ms tick that mirrors it runs with a render, not at idle:
        # without this call a row added by the Add button sat in the tab's list while the pane still said "The render
        # queue is empty" (measured live 2026-12-02).
        self.processTab.refreshQueueRows()

    def _start_batch_queue_steps(self, steps, total: int) -> None:
        """Drive a sliced folder add: one file per turn of the event loop, the window live in between."""
        self._batchQueueSteps = steps
        self._batchQueueTotal = max(1, int(total))
        self._batchQueueCount = 0
        self._batchAddBlockedPath = None
        self._pump_batch_queue_steps()

    def _pump_batch_queue_steps(self) -> None:
        """One slice: one file, then hand the event loop a turn (a repaint, a press, the modal's own loop)."""
        steps = getattr(self, "_batchQueueSteps", None)
        if steps is None:
            return
        try:
            next(steps)
        except StopIteration as stop:
            self._batchQueueSteps = None
            if stop.value is not None:
                # A control verb's folder add hit a would-be overwrite: the path travels out in the
                # generator's return, never through a modal.
                self._batchAddBlockedPath = stop.value
            return
        self._batchQueueCount += 1
        if self._batchQueueCount % 25 == 0:
            from src.ui.text import i18n

            NotificationOverlay(
                i18n.trf(
                    "ui.background.main_window.adding_videos",
                    current=self._batchQueueCount,
                    total=self._batchQueueTotal,
                ),
                self,
                timeout=600,
            )
        QTimer.singleShot(0, self._pump_batch_queue_steps)


    def startRender(self, renderQueue=None):
        from src.ui.text import i18n

        # Remember the model this job runs with: the upscale list's first entry is an accident of the file listing (a 4x
        # model on top), and the next start should open with the model the user actually chose.
        try:
            general = self.page_handles.general
            if general.upscaleCheckBox.isChecked():
                chosen = general.upscaleModelComboBox.currentText()
                from src.ui import model_catalogue

                raw_chosen = getattr(model_catalogue, "raw_model_label", lambda label: label)(chosen)
                if raw_chosen and str(self.settings.settings.get("last_upscale_model", "")) != str(raw_chosen):
                    self.settings.writeSetting("last_upscale_model", str(raw_chosen))
        except Exception:
            pass
        if not renderQueue:
            renderQueue = self.renderQueue
        if not renderQueue.getQueue():
            NotificationOverlay(i18n.translate("ui.background.main_window.render_queue_empty"), self, timeout=1500)
            return
        # An input that cannot be read is refused HERE: the backend's probe of an empty/unreadable path used to raise
        # (ZeroDivisionError on a zero fps) and the pane reported a traceback for what is really "no file chosen".
        from src.ui.queue.render_jobs import missing_input, no_pending_job

        # NOTHING WOULD RUN: every row is done, failed or cancelled. The pass takes `pending` rows only, so this start
        # used to disable the page, open the Render Queue tab and switch the transport to "running" only to end in the
        # same tick with no job at all - the "it tries to start and then rolls back" of 2026-12-11 (the queue then held
        # one row left `failed` by the cancel). Refused BEFORE anything moves, with the reason on screen.
        if no_pending_job(renderQueue.getQueue()):
            NotificationOverlay(i18n.translate("ui.background.main_window.nothing_to_render"),
                                self, timeout=2500)
            return
        why = missing_input(renderQueue.getQueue())
        if why:
            log(f"render refused: {why}")
            NotificationOverlay(i18n.trf("ui.background.main_window.cannot_start", why=why), self, timeout=2500)
            return
        # ASK BEFORE MUTATING ANYTHING ((measured 2026-11-28)
        # подвисает"). The confirmation used to arrive AFTER this method had already disabled the page, hidden the
        # QRhi preview and told the transport the job was running - so the person saw the UI switch to "rendering" and
        # stall (hiding a QRhiWidget rebuilds its surface; on Wayland that is exactly where `eglSwapBuffers failed`
        # comes from) only then to be asked whether to render at all. A question about whether to start must not change
        # the state it is asking about: the modal now comes first, and a "No" leaves the window exactly as it was.
        if not self.processTab.checkForOverwrite(renderQueue):
            return
        self.page_handles.proc.startRenderButton.setEnabled(False)
        self.page_handles.proc.VideoPreview.setVisible(False)
        self.page_handles.proc.previewLabel.setVisible(True)

        self.disableProcessPage()

        # The confirmation was answered above; asking again here would open the modal a second time.
        self.processTab.run(renderQueue, confirm_overwrite=False)

    def disableProcessPage(self):
        # Only these locks survive a run, and they guard the job itself rather than the form:
        # - the rendered-preview controls (a preview render clears the queue and would start
        #   a second backend job under the running pass), and
        # - the input path field (below).
        # Everything else stays editable: a running job encodes from the snapshot taken when
        # it was queued, settings hold pending edits until Apply, the next queued item reads
        # the widgets as they stand when it is added, and the queue consumer holds the current
        # row object and re-scans by status at each take - so removing, reordering and
        # cancelling rows mid-run is safe and stays allowed.
        self.page_handles.proc.RenderedPreviewControlsContainer.setEnabled(False)
        # The input path field too: typing a path mid-render would queue it unprobed
        # (stale dimensions), and the Select button - which probes - stays usable.
        self.page_handles.general.inputFileText.setEnabled(False)

    def enableProcessPage(self):
        """Undo `disableProcessPage`'s locks (see there)."""
        self.page_handles.proc.RenderedPreviewControlsContainer.setEnabled(True)
        self.page_handles.general.inputFileText.setEnabled(True)

    def loadVideo(self, inputFile, multi_file=False):
        from src.ui.text import i18n

        if "{MULTIPLE_FILES}" in inputFile.strip().replace(" ", ""):
            return
        if inputFile == "":
            NotificationOverlay(i18n.translate("ui.background.main_window.select_video_file"), self, timeout=1500)
            return
        if multi_file:
            from src.ui.tasks.batch_probe import BatchProbeThread
            from src.media.video_scan import video_files

            self.page_handles.general.outputFileText.setEnabled(False)
            # The batch is REPLACED by a new folder, never appended to: picking a folder twice used to double every
            # entry, and the queue add then reported every file as "already in queue".
            self.batchVideos = []
            self.batchInfo = {}
            self.batchSkipped = []
            self._batchAddPending = False
            files = video_files(inputFile)
            if not files:
                NotificationOverlay(
                    i18n.translate("ui.background.main_window.no_valid_videos"), self, timeout=1500
                )
                return
            self.page_handles.general.inputFileText.setText(" { MULTIPLE_FILES } ")
            self.page_handles.general.inputFileText.setEnabled(False)
            self.videoWidth = 0
            self.videoHeight = 0
            self.videoFps = 0
            self.videoLength = 0
            self.videoFrameCount = 0
            self.videoEncoder = i18n.translate("ui.background.main_window.multi_file")
            self.videoBitrate = i18n.translate("ui.background.main_window.multi_file")
            self.videoContainer = i18n.translate("ui.background.main_window.multi_file")
            self.colorSpace = i18n.translate("ui.background.main_window.multi_file")
            self.pixelFMT = i18n.translate("ui.background.main_window.multi_file")
            self.videoHDR = i18n.translate("ui.background.main_window.multi_file")
            self.videoBitDepth = i18n.translate("ui.background.main_window.multi_file")
            self._startBatchProbe(files, total=len(files))
            self.page_handles.general.outputFileSelectButton.setEnabled(True)
            self.page_handles.general.openOutputFolderButton.setEnabled(True)
            self.isVideoLoaded = True
            self.updateVideoGUIDetails()
            return
        else:
            self._probeInputFile(inputFile)

    def _probeInputFile(self, inputFile: str) -> None:
        """Read ONE file on a thread; the window keeps painting while the backend starts.

        The freeze this replaces (measured 2026-12-08): `VideoLoader` starts a whole `rve-backend.py` interpreter, and it
        ran on the GUI thread - 0.35 s per process, twice (the settings tab probed the same path again for its colour
        tags), so the first selection froze the window for 1.2 s before any inference and before the queue existed.

        What the async form must NOT change: until the probe lands the app reports `isVideoLoaded = False`, so the
        queue/start gates stay exactly as closed as they were while the window was frozen; `videoProbePending` names
        the path so the settings tab neither probes it again nor rebuilds the command from stale values; and the
        probe is applied only if its generation is still current, so choosing a second file cannot be answered by
        the first file's result.
        """
        from src.ui.tasks.input_probe import InputProbeThread

        self._inputProbeGeneration = getattr(self, "_inputProbeGeneration", 0) + 1
        generation = self._inputProbeGeneration
        self.videoProbePending = inputFile
        self.isVideoLoaded = False
        # The field states the path at once: the output-path derivation reads it, and the settings tab must see which
        # file is being read (it returns early while `videoProbePending` names it).
        self.page_handles.general.inputFileText.setText(inputFile)

        probe = InputProbeThread(inputFile, self)
        probe.probed.connect(lambda loader, gen=generation, path=inputFile: self._inputProbed(gen, path, loader))

        def _reap() -> None:
            probe.deleteLater()

        probe.finished.connect(_reap)
        # Keep the previous thread referenced until the new one starts: a local-only reference can be collected while
        # the C++ side is still running (Qt owns the thread, but the Python wrapper's lifetime is ours).
        self._inputProbe = probe
        probe.start()

    def _inputProbed(self, generation: int, path: str, loader) -> None:
        """Apply one finished probe - if the user has not picked another file in the meantime."""
        # A probe that arrives for a file the person has already replaced is dropped SILENTLY: the two prints that
        # named the entry and the drop were diagnostics for the stale-tree bug, and every file selection wrote them
        # (measured 2026-12-09).
        if generation != getattr(self, "_inputProbeGeneration", 0):
            return
        self.videoProbePending = None
        if loader is None:
            # An invalid file or a backend that would not start: the window says so and stays on no input, exactly
            # as the synchronous path did.
            from src.ui.text import i18n

            NotificationOverlay(i18n.translate("ui.background.main_window.not_valid_input"), self, timeout=1500)
            self.page_handles.general.inputFileText.setText("")
            return
        self.videoProbe = loader
        self.videoProbePath = path
        self.videoWidth = loader.width
        self.videoHeight = loader.height
        self.videoFps = loader.fps
        self.videoLength = loader.duration
        self.videoFrameCount = loader.total_frames
        self.videoEncoder = loader.codec_str
        self.videoBitrate = loader.bitrate
        self.videoContainer = loader.videoContainer
        self.colorSpace = loader.color_space
        self.pixelFMT = loader.pixel_format
        self.videoHDR = loader.is_hdr
        self.videoBitDepth = loader.bit_depth

        self.page_handles.general.outputFileText.setEnabled(True)
        self.page_handles.general.outputFileSelectButton.setEnabled(True)
        self.page_handles.general.openOutputFolderButton.setEnabled(True)
        self.isVideoLoaded = True
        self.updateVideoGUIDetails()
        # The probe just landed: let the encoder settings see the window's loader NOW, so the source-matching
        # delivery format (10-bit clip -> `yuv420p (10 bit)`) is selected and the command rebuilt at load time.
        # Without this call `updateFFMpegCommand` only ran on the next settings change (a codec switch), so the
        # pixel format stayed at the stored 8-bit default until the user touched the encoder row.
        try:
            self.settingsTab.updateFFMpegCommand()
        except Exception as exc:
            log(f"settings: updateFFMpegCommand after input probe failed: {exc}")

    def _batch_probe_reading(self) -> bool:
        """Whether a folder read is still filling `batchVideos` (`_startBatchProbe` clears the handle when it ends)."""
        return getattr(self, "_batchProbe", None) is not None

    def _run_deferred_batch_add(self) -> None:
        """Run the folder add a press asked for while the read was still going - once, over the whole folder.

        Cleared before the call so the add cannot re-defer (the handle is already `None` on this path) and so a
        failed add does not repeat on the next completion.
        """
        if not self._batchAddPending:
            return
        self._batchAddPending = False
        self.addToRenderQueue()

    def _startBatchProbe(self, files, total: int) -> None:
        """Read the folder on a thread: the window keeps painting and every record shows up as progress.

        This used to be a loop of `VideoLoader` on the GUI thread, one backend interpreter per file (0.16 s each here,
        so half a minute for 200 files), and it re-ran for every file again when the batch was added to the queue.
        """
        from src.ui.text import i18n
        from src.ui.tasks.batch_probe import BatchProbeThread

        if getattr(self, "_batchProbe", None) is not None:
            self._batchProbe.wait()
        probe = BatchProbeThread(files, self)
        self._batchProbe = probe
        seen = {"count": 0}

        def on_record(record: dict) -> None:
            seen["count"] += 1
            path = record.get("path")
            if not record.get("valid") or not path:
                # The folder named this file; the probe refused it. It is remembered BY NAME so the add reports it,
                # instead of the file simply not existing as far as the queue is concerned (defect 11, 2026-12-08).
                if path and path not in self.batchSkipped:
                    self.batchSkipped.append(path)
                return
            self.batchInfo[path] = record
            if path not in self.batchVideos:
                self.batchVideos.append(path)
            if seen["count"] % 10 == 0:
                NotificationOverlay(
                    i18n.trf("ui.background.main_window.reading_videos",
                             current=seen["count"], total=total),
                    self, timeout=600,
                )

        def on_done(records) -> None:
            # The handle goes first: from here on `batchVideos` is the whole folder, so a deferred add sees all of it.
            self._batchProbe = None
            if not self.batchVideos:
                if self.batchSkipped:
                    # Every file was refused: the read's own notice is the answer - the names, at the moment they were
                    # refused (the queue add never says anything about refused files; see `batch_add_message`).
                    refused = ", ".join(os.path.basename(path) for path in self.batchSkipped)
                    NotificationOverlay(
                        i18n.trf("ui.background.main_window.no_videos_read",
                                 count=len(self.batchSkipped), names=refused),
                        self, timeout=2500,
                    )
                else:
                    NotificationOverlay(
                        i18n.translate("ui.background.main_window.no_valid_videos"), self, timeout=2000
                    )
                self._batchAddPending = False
                self.page_handles.general.inputFileText.setText("")
                self.page_handles.general.inputFileText.setEnabled(True)
                return
            # The folder's OWN total, so the read and the add count the same population: the files the probe refused
            # are named here, at the moment they are refused, instead of turning up in the add's "skipped" beside a
            # denominator they were never part of (measured 2026-12-10: 124 files, 4 unreadable, "Loaded 120" then
            # "Added 119, skipped: <5 names>").
            loaded = len(self.batchVideos)
            unreadable = len(self.batchSkipped)
            if unreadable:
                refused = ", ".join(os.path.basename(path) for path in self.batchSkipped)
                NotificationOverlay(
                    i18n.trf("ui.background.main_window.loaded_of_videos",
                             loaded=loaded, total=loaded + unreadable, count=unreadable, names=refused),
                    self, timeout=2500,
                )
            else:
                NotificationOverlay(i18n.trf("ui.background.main_window.loaded_videos", loaded=loaded), self, timeout=1500)
            self._run_deferred_batch_add()

        def on_failed(message: str) -> None:
            self._batchProbe = None
            self._batchAddPending = False
            NotificationOverlay(i18n.trf("ui.background.main_window.could_not_read_folder", message=message),
                                self, timeout=2500)

        probe.record.connect(on_record)
        probe.completed.connect(on_done)
        probe.failed.connect(on_failed)
        probe.start()

    # input file button
    def openInputFile(self):
        """
        Opens a video file and checks if it is valid,

        if it is valid, it will set self.inputFile to the input file, and set the text input field to the input file path.
        if it is not valid, it will give a warning to the user.

        > IMPLEMENT AFTER SELECT AI >  Last, It will enable the output select button, and auto create a default output file

        *NOTE
        This function will set self.videoWidth, self.videoHeight, and self.videoFps

        """
        from src.ui.text import i18n

        fileFilter = i18n.translate("ui.background.main_window.filter_video_files")
        inputFile, _ = QFileDialog.getOpenFileName(
            parent=self,
            caption=i18n.translate("ui.background.main_window.select_file"),
            dir=self.settings.settings["last_input_folder_location"] if os.path.exists(self.settings.settings["last_input_folder_location"]) else self.homeDir,
            filter=fileFilter,
        )
        self.loadVideo(inputFile)
        self.settings.writeSetting("last_input_folder_location", str(os.path.dirname(inputFile)))
    
    def openBatchFiles(self):
        from src.ui.text import i18n

        inputFolder = QFileDialog.getExistingDirectory(
            self,
            caption=i18n.translate("ui.background.main_window.select_input_directory"),
            dir=self.homeDir,
        )
        self.loadVideo(inputFolder, multi_file=True)

    def importCustomModel(self, format: str):
        """
        *args
        format: str
            The format of the model to import (pytorch, ncnn)
        """
        from src.ui.text import i18n

        if format == "pytorch":
            fileFilter = i18n.translate("ui.background.main_window.filter_pytorch_model")

            modelFile, _ = QFileDialog.getOpenFileName(
                parent=self,
                caption=i18n.translate("ui.background.main_window.select_pytorch_model"),
                dir=self.homeDir,
                filter=fileFilter,
            )
               
            if modelFile == "":
                RegularQTPopup(i18n.translate("ui.background.main_window.select_model_file"))
                return
            
            outputModelPath = os.path.join(
                CUSTOM_MODELS_PATH, os.path.basename(modelFile)
            )
            FileHandler.copyFile(modelFile, CUSTOM_MODELS_PATH)

            if os.path.isfile(outputModelPath):
                NotificationOverlay(
                    i18n.translate(
                        "ui.background.main_window.model_imported"
                    ),
                    self,
                    timeout=1500,
                )
            else:
                NotificationOverlay(
                    i18n.translate("ui.background.main_window.model_import_failed"), self, timeout=1500
                )

        elif format == "ncnn":
            binFileFilter = i18n.translate("ui.background.main_window.filter_ncnn_bin")
            modelBinFile, _ = QFileDialog.getOpenFileName(
                parent=self,
                caption=i18n.translate("ui.background.main_window.select_ncnn_bin"),
                dir=self.homeDir,
                filter=binFileFilter,
            )
            if modelBinFile == "":
                RegularQTPopup(i18n.translate("ui.background.main_window.select_bin_file"))
                return
            modelParamFile, _ = QFileDialog.getOpenFileName(
                parent=self,
                caption=i18n.translate("ui.background.main_window.select_ncnn_param"),
                dir=os.path.dirname(modelBinFile),
                filter=os.path.basename(modelBinFile).replace(".bin", ".param"),
            )
            if modelParamFile == "":
                RegularQTPopup(i18n.translate("ui.background.main_window.select_param_file"))
                return
            outputModelFolder = os.path.join(
                CUSTOM_MODELS_PATH,
                os.path.basename(modelBinFile).replace(".bin", ""),
            )
            FileHandler.createDirectory(outputModelFolder)
            outputBinPath = os.path.join(
                outputModelFolder, os.path.basename(modelBinFile)
            )
            FileHandler.copyFile(modelBinFile, outputModelFolder)
            outputParamPath = os.path.join(
                outputModelFolder, os.path.basename(modelParamFile)
            )
            FileHandler.copyFile(modelParamFile, outputModelFolder)

            if os.path.isfile(outputBinPath) and os.path.isfile(outputParamPath):
                NotificationOverlay(
                    i18n.translate(
                        "ui.background.main_window.model_imported"
                    ),
                    self,
                    timeout=1500,
                )

            else:
                NotificationOverlay(
                    i18n.translate("ui.background.main_window.model_import_failed"), self, timeout=1500
                )

       
    # output file button
    def openOutputFolder(self):
        """The Select Output Folder button: the ONE explicit "use this directory" action.

        It may replace even a path the user typed (`src/core/output_path.py::apply_chosen`) - the user just asked - and
        it persists the directory under the old key so a restart with no stored path still knows the folder. The file
        NAME is then derived from the input and the options, in that folder.

        Two defects of the old body went with it: it joined the dialog's folder onto an already-absolute path, and with
        no video loaded `setDefaultOutputFile` returned `None`, so `os.path.join(folder, None)` raised `TypeError` on
        a button that is only enabled once a video is loaded.
        """
        from src.ui.text import i18n

        general = self.page_handles.general
        current = output_path_io.directory_for(
            general.outputFileText.text(), output_path_io.stored_directory(self.settings, self.homeDir))
        outputFolder = QFileDialog.getExistingDirectory(
            self,
            caption=i18n.translate("ui.background.main_window.select_output_directory"),
            dir=current,
        )
        if not outputFolder:
            return
        if not self.isVideoLoaded:
            output_path_io.store_directory(self.settings, outputFolder)
            return
        output_path_io.apply_chosen(general, self._outputDerivation(outputFolder), self.settings)

    def _check_dependency_updates(self):
        start_time = time.time()
        try:
            startup_io.update_available_dependencies()
        except Exception as _update_exc:
            log(f"dependency update check failed: {_update_exc}")
        end_time = time.time()
        log("Dependency update time: " + str(end_time - start_time))

    def shutdown(self):
        """Every exit path ends here: `app.quit()` never delivers `closeEvent`.

        A quit (the control surface does it, and so does any non-window exit) left the backend render process ALIVE and
        both shared segments in `/dev/shm` - the orphan then held the GPU and the next render "did nothing" (measured
        2026-11-22: a render was still running after the window was gone). This is wired to `aboutToQuit`, which Qt
        emits however the loop ends.
        """
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        # Pending settings belong to the user even when the quit does not deliver a closeEvent (`app.quit()`): write
        # the harvest Apply would write, without applying live theme/language/scale effects during teardown.
        try:
            tab = getattr(self, "settingsTab", None)
            persist = getattr(tab, "persist_pending_settings", None)
            if callable(persist):
                persist()
        except Exception:
            pass
        # QThreads die with their object unless they are joined: the window's close is the last moment they can be.
        # `QThread: Destroyed while thread is still running` (measured 2026-11-28) is what an unjoined one prints.
        try:
            self.homeTab.stop_notes_fetch()
        except Exception:
            pass
        try:
            self.processTab.stop_all_threads()
        except Exception:
            pass
        if hasattr(self, "processTab"):
            try:
                self.processTab.killRenderProcess()
            except Exception:
                pass
            try:
                self.processTab.closePausedSharedMemory()
            except Exception:
                pass
        # The file probes own QThreads too (`InputProbeThread`, `BatchProbeThread`): a window closed while a folder or
        # file is still being read must not destroy a running QThread (Qt aborts with 0xc0000409 at exit).
        for _probe_attr in ("_inputProbe", "_batchProbe"):
            probe = getattr(self, _probe_attr, None)
            if probe is None:
                continue
            try:
                if probe.isRunning():
                    probe.requestInterruption()
                    probe.wait(2000)
                if not probe.isRunning():
                    setattr(self, _probe_attr, None)
            except Exception:
                pass

    def closeEvent(self, event):

        from src.ui.dialogs.toolkit_dialogs import confirm
        from src.ui.text import i18n

        if getattr(self, "_skip_close_confirmation", False) or confirm(
            self, i18n.translate("ui.background.main_window.confirm_exit")
        ):
            # Remember the size/position/state at the moment the window actually closes, read from the live window
            # (`src/ui/shell/window.py` owns the clamp on the way back in). Saved before `shutdown()` because that is
            # the last moment the window still has its real geometry.
            from src.ui.shell.window import save_window_geometry

            # Pending edits (the Process page's Encoder Options presets have no visible Apply button there) are saved
            # before the geometry write: closing the window is an exit, not a Discard. No live effects are applied.
            try:
                tab = getattr(self, "settingsTab", None)
                persist = getattr(tab, "persist_pending_settings", None)
                if callable(persist):
                    persist()
            except Exception:
                pass
            save_window_geometry(self, self.settings)
            FileHandler.removeFolder(TEMP_DOWNLOAD_PATH)
            self.shutdown()
            event.accept()
        else:
            event.ignore()



def main(file_to_open=None):
    import time as _time

    _t0 = _time.perf_counter()
    _timing = bool(os.environ.get("RVE_STARTUP_TIMING"))

    def _stamp(label: str) -> None:
        if _timing:
            print(f"startup {_time.perf_counter() - _t0:6.2f}s  {label}", flush=True)

    # A hung window must be dumpable without ptrace (this host runs yama ptrace_scope=1, so py-spy/gdb cannot attach):
    # `kill -USR1 <pid>` writes every thread's Python stack next to log.txt.
    try:
        from src.ui.devtools import fault_stack

        fault_stack.install(os.path.dirname(os.path.abspath(__file__)))
    except Exception as _stack_exc:
        print(f"[stack] dump handler unavailable: {_stack_exc}", flush=True)

    # The surface format stays the platform default, like every other Qt application on this machine: the reference app
    # (Telegram Desktop 7.2.9) never touches `QSurfaceFormat`, and the "desktop shows through the window" artifact turned
    # out to be environment-level (it reproduces in the sibling app and tdesktop on the same GNOME/NVIDIA session and is
    # invisible in screenshots - projects/rve/docs/sessions/session-2026-11-22.md §20). Asking for an alpha-less surface is kept as
    # an explicit experiment, not as a default deviation.
    if os.environ.get("RVE_UI_ALPHA0"):
        from PySide6.QtGui import QSurfaceFormat

        _surface_format = QSurfaceFormat.defaultFormat()
        _surface_format.setAlphaBufferSize(0)
        QSurfaceFormat.setDefaultFormat(_surface_format)
        print("[window] RVE_UI_ALPHA0: surface format without an alpha channel", flush=True)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    # ONE RVE instance per user session (the old QLockFile block was commented out). `--allow-multiple` / `--unlock`
    # or RVE_ALLOW_MULTIPLE=1 bypass it; headless test/probe platforms skip it so they never collide with a live
    # desktop window. The held QLockFile must stay referenced until main() unlocks it before the hard exit.
    instance_lock = None
    if not single_instance.headless_session() and not single_instance.alternative_allowed():
        instance_lock = single_instance.acquire()
        if instance_lock is None:
            try:
                from src.ui.text import i18n

                i18n.ensure_configured(app)
                message = i18n.tr(_INSTANCE_RUNNING_TEXT)
                instance_title = i18n.tr(_INSTANCE_RUNNING_HEADING)
            except Exception:
                message = _INSTANCE_RUNNING_TEXT_FALLBACK
                instance_title = _INSTANCE_RUNNING_HEADING_FALLBACK
            print("Another instance is already running. Use --allow-multiple (or --unlock) to start another copy.",
                  flush=True)
            # Use the app's own message window (`RegularQTPopup`), not a stock QMessageBox. This process exits right
            # after the popup, so install the normal toolkit/RVE look first for this one window.
            try:
                from src.ui.theme import toolkit_boot, toolkit_theme

                toolkit_boot.ensure()
                if toolkit_theme.enabled():
                    toolkit_theme.install(app)
                else:
                    app.setPalette(toolkit_theme.qt_palette())
            except Exception:
                pass
            try:
                RegularQTPopup(message, title=instance_title, kind="warning")
            except Exception:
                pass
            return 0
    # WHICH API the preview pane asks for is decided ONCE here, before any QRhiWidget exists: an explicit request is
    # probed (OpenGL needs a 3.3 CORE context - the baked `.qsb` shaders are GLSL 330 / 300 es), a rejected one falls
    # down the platform's ladder, and a machine with nothing usable resolves to `null` so the page builds its raster
    # pane instead of painting a dead one. The answer is remembered, so the next launch starts on the API that worked.
    try:
        from src.ui.shell import rhi_surface

        _rhi_backend, _rhi_reason = rhi_surface.resolve_at_startup()
        log(f"preview RHI backend: {_rhi_backend}" + (f" ({_rhi_reason})" if _rhi_reason else ""))
    except Exception as _rhi_exc:
        log(f"RHI backend resolution failed: {_rhi_exc}")
    # The interface language goes in BEFORE any window exists: the pages call `QCoreApplication.translate(...)` while
    # they build, so installing the translator here means the first paint is already in the chosen language, not
    # English repainted into it after the window is up. `src/ui/text/i18n.py` owns the table and the toolkit binding; the
    # value comes from `settings.txt` (`language`), and an unknown one reads as English.
    try:
        from src.ui.text import i18n

        # Early on purpose: the window owner (`MainWindowShell.build`) guarantees the same configuration for every
        # other entry point, but doing it before the window exists is what makes the FIRST paint translated.
        _language = i18n.ensure_configured()
        log(f"interface language: {_language}")
    except Exception as _i18n_exc:
        # A language is a preference, not a precondition: the app runs in English rather than not at all.
        import traceback

        log("interface language failed:\n" + traceback.format_exc())
    # Before the theme: `toolkit_theme.install` imports the toolkit, and without the path it would "fail" into RVE's
    # own palette and log an error nobody reads - the app would then run with toolkit widgets on a stock palette.
    try:
        from src.ui.theme import toolkit_boot
        toolkit_boot.ensure()
    except Exception as _boot_exc:
        log(f"toolkit bootstrap failed: {_boot_exc}")
    # The look has exactly one owner at a time. With a toolkit migration on, `ThemeManager` writes the palette
    # (`src/ui/theme/toolkit_theme.py` maps RVE's colours onto its tokens); otherwise RVE's own palette is applied as
    # before. Installing the theme here, before the window exists, is deliberate: every widget is then built against
    # the palette it will keep - the previous placement (after `setupUi`) lost the race against
    # `MainWindow.setPalette(standardPalette())` and left half the tree on Fusion defaults.
    # THE HANG INSTRUMENT: `kill -USR1 <pid>` dumps every thread's Python stack from inside the process (no ptrace on
    # this host). It was written on 2026-11-22 and never installed, so a freeze had no instrument at all while seven
    # empty files from a single session looked like seven hangs (2026-12-08). Cost until the signal: one registration.
    try:
        from src.ui.devtools import fault_stack
        fault_stack.install(os.getcwd())
    except Exception as _stack_exc:
        log(f"hang-stack handler not installed: {_stack_exc}")
    _stamp("QApplication ready")
    theme_installed = False
    try:
        from src.ui.theme import toolkit_theme
        if toolkit_theme.enabled():
            for line in toolkit_theme.install(app):
                log("toolkit theme: " + line)
            theme_installed = True
    except Exception as _theme_exc:
        # No theme = no tokens = panels that paint nothing (a compositor shows the desktop through them) and stock
        # controls painted black. Fail visibly instead of handing out a ghost window.
        import traceback

        log("toolkit theme failed:\n" + traceback.format_exc())
        raise
    if not theme_installed:
        # The theme is off: apply RVE's own palette, which now lives with the token table it mirrors
        # (`toolkit_theme.qt_palette()`) rather than in the deleted `src/ui/QTstyle.py`.
        from src.ui.theme.toolkit_theme import qt_palette
        app.setPalette(qt_palette())

    # setting the pallette
    _stamp("theme installed")
    window = MainWindow(file_to_open=file_to_open)
    _stamp("MainWindow built")

    # The app's canonical install site: one ordered graph (rail, then current page), one owner of the
    # NavigationManager registration order. Idempotent — MainWindow installs the same graph for the other
    # entry points that construct it directly (live harness, tests).
    try:
        from src.ui.navigation.app_navigation import install as _install_app_navigation
        _install_app_navigation(window)
    except Exception as _nav_exc:
        log(f"[nav] graph install failed: {_nav_exc}")

    # Polishing before the window exists prepares the palette/stylesheet pass; the first paint itself happens on show
    # (the earlier pre-show `window.grab()` cost ~0.3 s here and had to be discarded when show painted again). Hidden
    # stack pages are warmed after that first frame exists - see the chunked pass after the drain below (measured
    # 2026-12-16: grabbing all 29 stack pages before show cost ~0.7 s of launch latency with no visible benefit until a
    # switch).
    window.ensurePolished()

    def _collect_hidden_pages(widget, pages, seen_stacks) -> None:
        """Collect every page of every stack under `widget` (inner stacks recurse; each stack is visited once)."""
        for stack in widget.findChildren(QStackedWidget):
            if id(stack) in seen_stacks:
                continue
            seen_stacks.add(id(stack))
            current = stack.currentIndex()
            for index in range(stack.count()):
                page = stack.widget(index)
                if page is not None:
                    pages.append(page)
                    _collect_hidden_pages(page, pages, seen_stacks)
            stack.setCurrentIndex(current)

    _stamp("pages polished")
    # Create the native window before show() so the first paint has a backingstore/RHI surface; the real paint and
    # settle happen in the drain turns below.
    window.create()
    _stamp("window created")
    # One call, one state - `show()` after `showFullScreen()` asks the platform for a NORMAL window again, and
    # QtWayland/GNOME can end up with a state/frame that disagrees with the surface geometry.
    #
    # `--fullscreen` means MAXIMIZED, not `showFullScreen()`: borderless fullscreen is by definition a window with no
    # decorations, which the user called "уродский, буквально без CSD" (2026-11-22). Maximized keeps the title bar and
    # still covers the screen. The borderless case is its own flag, because it is its own thing.
    if "--borderless-fullscreen" in sys.argv:
        window.showFullScreen()
    elif "--fullscreen" in sys.argv:
        window.showMaximized()
    else:
        window.show()
    # Drain the event loop before handing control to app.exec(). `show()` only QUEUES the map and the first paint, and
    # the toolkit settles its controls on 0-timers (style/scale application, text layout, deferred re-layout): without
    # these turns the first frame the window manager presents is the pre-settle one - measured as a dark page until the
    # first input. The reference host drains four turns for the same reason (its lifecycle paints and flushes frame 1
    # before releasing deferred work).
    _stamp("shown")
    for _turn in range(4):
        app.processEvents()
        _stamp(f"drain turn {_turn + 1} done")
    window.repaint()
    _stamp("first frame drained")
    app.processEvents()
    _stamp("post-drain turn done")

    # Warm every remaining stack page AFTER the first frame: a QStackedWidget lays a page out the first time it is
    # shown, and the toolkit settles its text engine/control style on that same first paint, so a cold page showed
    # one empty frame on switch (user report). One grab per event-loop turn keeps the work off the visible launch
    # path and lets input between pages; the visible page was already painted before show.
    _warm_pages: list[object] = []
    _collect_hidden_pages(window, _warm_pages, set())
    _warm_index = 0

    def _warm_next_page() -> None:
        nonlocal _warm_index
        if _warm_index >= len(_warm_pages):
            _stamp("stack pages warmed")
            return
        page = _warm_pages[_warm_index]
        _warm_index += 1
        try:
            page.ensurePolished()
            page.grab()
        except RuntimeError:
            pass
        if _warm_index < len(_warm_pages):
            QTimer.singleShot(0, _warm_next_page)
        else:
            _stamp("stack pages warmed")

    QTimer.singleShot(0, _warm_next_page)

    # `aboutToQuit` fires for every way the loop ends; `closeEvent` only for a window close, and the control surface (and
    # any `app.quit()`) bypasses it. Without this the backend render process survived the window and held the GPU.
    app.aboutToQuit.connect(window.shutdown)
    startup_io.install_sigint_quit(app, window=window)
    exit_code = app.exec()
    # The event loop has ended and `shutdown` has joined every QThread it knows. Deliver deferred deletes while Qt is
    # still healthy, record the exit in the app log, flush the streams, then leave: on Windows through TerminateProcess
    # via `exit_flow.hard_exit` (2026-12-19 close crash: `sys.exit` -> ExitProcess/DLL detach while a Qt helper thread
    # was alive aborted in Qt6Core with 0xc0000409). Logs/settings/geometry are already written.
    from src.app import exit_flow
    exit_flow.drain_deferred_deletes(app)
    try:
        log(f"exit: event loop returned {exit_code}")
    except Exception:
        pass
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.flush()
        except Exception:
            pass
    if instance_lock is not None:
        try:
            instance_lock.unlock()
        except Exception:
            pass
    if sys.platform == "win32":
        exit_flow.hard_exit(exit_code)
    sys.exit(exit_code)


"""
custom command args
--debug: runs the app in debug mode
--fullscreen: starts maximized (decorated); --borderless-fullscreen: real fullscreen, no frame
--swap-flatpak-checks: swaps the flatpak checks, ex if the app is running in flatpak, it will run as if it is not
--allow-multiple (alias --unlock): start another instance even if one is already running (also RVE_ALLOW_MULTIPLE=1)
"""

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    if "--debug" in sys.argv:
        import trace

        tracer = trace.Trace(
            ignoredirs=[sys.prefix, sys.exec_prefix], trace=True, count=False
        )
        tracer.run("main()")
    else:
        file_to_open = sys.argv[1] if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]) else None
        main(file_to_open)
