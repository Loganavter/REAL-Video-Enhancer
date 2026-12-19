import importlib.util
import os
import sys


def main(argv: list[str]) -> int:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    src = os.path.join(repo, "src")
    if src not in sys.path:
        sys.path.insert(0, src)

    from PySide6.QtWidgets import QApplication

    app = QApplication(argv)
    from src.ui.theme import toolkit_boot
    from src.ui.theme import toolkit_theme

    toolkit_boot.ensure()
    toolkit_theme.install(app)

    spec = importlib.util.spec_from_file_location("rve_app", os.path.join(repo, "REAL-Video-Enhancer.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    window = module.MainWindow()
    width = int(os.environ.get("RVE_LIVE_WIDTH", "1163"))
    height = int(os.environ.get("RVE_LIVE_HEIGHT", "900"))
    window.resize(width, height)
    window.show()
    print(f"LIVE window {width}x{height} shown on {os.environ.get('DISPLAY', '?')}", flush=True)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
