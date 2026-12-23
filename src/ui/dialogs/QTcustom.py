import os
import time


from PySide6.QtCore import QThread, Signal, QMutex, QMutexLocker
from PySide6.QtCore import (
    Qt
)
from PySide6.QtGui import (
    QBrush,
    QColor
)
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QComboBox,
)
from ...Util import networkCheck

# W5: the seven popups are toolkit-backed. Their bodies live in `src/ui/dialogs/toolkit_dialogs.py`; this is the
# import surface the app already uses, plus the two thread classes the dialogs own and the ANSI helper that used to
# live here. Keeping the names here means no call site (and no harness test) changes.
from .toolkit_dialogs import (
    DisplayCommandOutputPopup,
    DownloadAndReportToQTThread,
    DownloadProgressPopup,
    IndependentQTPopup,
    NotificationOverlay,
    RegularQTPopup,
    SettingUpBackendPopup,
    SetupDownloadPopup,
    SubprocessThread,
    TextOutputPopup,
    ansi_to_html,
)
from ..text import i18n

__all__ = [
    "DisplayCommandOutputPopup",
    "DownloadAndReportToQTThread",
    "DownloadProgressPopup",
    "IndependentQTPopup",
    "NetworkCheckPopup",
    "NotificationOverlay",
    "RegularQTPopup",
    "SettingUpBackendPopup",
    "SetupDownloadPopup",
    "SubprocessThread",
    "TextOutputPopup",
    "UpdateGUIThread",
    "addNotificationToButton",
    "ansi_to_html",
    "disable_combobox_item",
    "disable_combobox_item_by_text",
    "hide_layout_widgets",
    "needs_network_else_exit",
    "remove_combobox_item_by_text",
    "show_layout_widgets",
]

def disable_combobox_item(combobox: QComboBox, index):
    """
    Disable a specific item in a QComboBox (making it visible but unselectable)
    
    Parameters:
        combobox: QComboBox widget
        index: Index of the item to disable
    """
    if 0 <= index < combobox.count():
        model = combobox.model()
        item = model.item(index)
        if item:
            # Remove the enabled flag to disable the item
            flags = item.flags() & ~Qt.ItemIsEnabled
            item.setFlags(flags)
            item.setForeground(QBrush(QColor(128, 128, 128)))  # Gray color

def disable_combobox_item_by_text(combobox: QComboBox, text):
    """
    Disable a specific item in a QComboBox by its text
    
    Parameters:
        combobox: QComboBox widget
        text: Text of the item to disable
    """
    index = combobox.findText(text)
    if index >= 0:
        disable_combobox_item(combobox, index)

def remove_combobox_item_by_text(combobox: QComboBox, text:str,):
    
    """
    removes a specific item in a QComboBox by its text (not case sensitive)
    """
    for idx in range(combobox.count()):
        if text.lower() in combobox.itemText(idx).lower():
            combobox.removeItem(idx)

def hide_layout_widgets(layout):
    # Iterate through all items in the layout and hide the widgets
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item is not None:
            widget = item.widget()
            if widget is not None:
                widget.setVisible(False)  # Hide the widget


def show_layout_widgets(layout):
    # Iterate through all items in the layout and show the widgets
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item is not None:
            widget = item.widget()
            if widget is not None:
                widget.setVisible(True)  # Show the widget


class UpdateGUIThread(QThread):
    """The process page's 100 ms clock.

    It used to read a 640x360 thumbnail the renderer published through a shared-memory block. That channel is gone
    (measured 2026-11-23), and the pane is fed at full
    resolution from the preview file the renderer writes anyway. It is also the tick of the export's display channel
    (`src/preview/transport/channel.py`, 2026-11-24): one `seq` per tick, only while the pane is visible and the transport runs.
    What is left is the clock - the log box, FPS/ETA, the status label and the pane's two painters run on it, and a
    render with no preview target used to freeze them.
    """

    #: One panel refresh. No payload: the picture is read from the pane's own block on this tick.
    tick = Signal()
    TICK_SECONDS = 0.1

    def __init__(self, parent=None):
        super().__init__()
        self._parent = parent
        self._stop_flag = False
        self._mutex = QMutex()

    def run(self):
        while True:
            with QMutexLocker(self._mutex):
                if self._stop_flag:
                    break
            self.tick.emit()
            time.sleep(self.TICK_SECONDS)

    def stop(self):
        with QMutexLocker(self._mutex):
            self._stop_flag = True


# The threads the popups own and the seven popups themselves are toolkit-backed now. Their bodies live in
# `src/ui/dialogs/toolkit_dialogs.py` (W5 of plan-rve-ui-on-toolkit); this module keeps the import surface the app
# already uses (`from .ui.QTcustom import ...`) and the helpers below that never belonged to a popup.
def NetworkCheckPopup(hostname="https://raw.githubusercontent.com") -> bool:
    if not networkCheck(hostname=hostname):
        RegularQTPopup(i18n.translate("No Network Connection"))
        return False
    # return true if network connection
    return True

def needs_network_else_exit():
    # Ask fresh: `constants.has_network()` caches its first answer forever, so a single failed probe at launch
    # (or a network that comes up later) would make every download action exit with "Network is required".
    if not networkCheck():
        RegularQTPopup(i18n.translate("Network is required for this action!\nPlease connect to a network."))
        os._exit(1)


def addNotificationToButton(button: QPushButton):
    notification = QLabel(button)
    notification.setFixedSize(10, 10)
    notification.setStyleSheet("background-color: red; border-radius: 5px;")
    notification.move(button.width() - 15, 5)
    notification.show()


if __name__ == "__main__":
    DownloadProgressPopup(
        link="https://github.com/TNTwise/Rife-Vulkan-Models/releases/download/models/ffmpeg",
        downloadLocation="ffmpeg",
        title="Downloading Python",  # i18n-ok: demo-only example in __main__, not production UI
    )