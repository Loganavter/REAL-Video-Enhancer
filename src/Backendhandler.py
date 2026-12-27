import json
import os
from typing import Callable

from . import app_paths
from .constants import BACKEND_PATH, CWD, PYTHON_EXECUTABLE_PATH
from .runtime.runner import frozen_child_environment

class BackendHandler:
    def __init__(self, parent, settings=None, *, fatal_error: Callable[[str], None] | None = None):
        self.parent = parent
        self.settings = settings
        self._fatal_error = fatal_error

    def getAvailableBackends(self):
        """Ask the backend which backends it has - with a plain subprocess, NOT the setup dialog.

        This runs during startup. It used to open `SettingUpBackendPopup`, a modal dialog with an icon, a label and a
        worker thread, for a command that answers in 0.12 s: measured 2026-11-22, the dialog cost 3.08 s of window time
        (and flashed a "Setting Up Backend" window on every launch). The dialog stays for the real setup, where there is
        something to watch. Manifest-backed runtimes are probed once per channel/stack root; the legacy plain probe
        runs only when legacy site-packages installs are not covered by an installed manifest root.
        """
        import subprocess

        # NOT under TEMP_DOWNLOAD_PATH: the app wipes that folder on startup (REAL-Video-Enhancer.py), which made the
        # cache cold on every launch - measured as a 3.3 s window for a list that had not changed.
        cache_path = BackendHandler._cache_path()
        stamp = self._backend_stamp()
        cached = BackendHandler._read_backends_cache(cache_path, stamp)
        if cached is None and cache_path == app_paths.backends_file():
            # A first run after the service-root move reads the old ~/.cache/REAL-Video-Enhancer copy
            # (untouched), then writes future results to the new path. Tests that point _cache_path at a
            # temp dir never read the host's legacy cache.
            cached = BackendHandler._read_backends_cache(BackendHandler._legacy_cache_path(), stamp)
        if cached is not None:
            return cached

        probes = self._probe_plan()
        if len(probes) <= 1:
            results = [
                BackendHandler._run_probe(probe, subprocess, frozen_child_environment)
                for probe in probes
            ]
        else:
            from concurrent.futures import ThreadPoolExecutor

            # Independent probes write nothing and share no mutable probe state; running them in a bounded pool
            # cuts the cold-start wall time from the sum of probe times to the slowest probe (measured 2026-12-27:
            # 3 probes ~3.3 s each sequentially, ~10.5 s total). Results stay indexed by plan position so the
            # aggregated report and the fatal-error popup remain deterministic in plan order.
            with ThreadPoolExecutor(max_workers=min(len(probes), 3)) as pool:
                futures = [
                    pool.submit(BackendHandler._run_probe, probe, subprocess, frozen_child_environment)
                    for probe in probes
                ]
                results = [future.result() for future in futures]

        raw_outputs = []
        for output, return_code in results:
            if "ERROR" in output or "TRACEBACK" in output or return_code == "1":
                # Preserve the existing fatal-error contract: one callback for the first failing probe
                # in plan order, then exit. The manifest probe loop reports failure the same way the
                # legacy probe did. The callback is injected by the composition root, so this module
                # stays UI-free; its absence still stops the launch with the same exit code.
                if self._fatal_error is not None:
                    self._fatal_error(output)
                raise SystemExit(1)
            raw_outputs.append(output)

        if len(raw_outputs) <= 1:
            output = self._filter_output(raw_outputs[0]) if raw_outputs else ""
            backends = self._parse_backends(output)
        else:
            backends, output = self._aggregate_outputs(raw_outputs)

        self._write_backends_cache(cache_path, stamp, backends, output)
        return backends, output

    @staticmethod
    def _run_probe(probe, subprocess_module, environment_factory):
        """Run one independent backend probe; return `(combined_output, return_code)`."""
        process = subprocess_module.run(
            probe["argv"],
            capture_output=True,
            text=True,
            timeout=60,
            env=environment_factory(probe.get("env")),
        )
        return (process.stdout or "") + (process.stderr or ""), str(process.returncode).strip()

    @staticmethod
    def _cache_path() -> str:
        """The writable backend cache, under the service root's `cache/`."""
        return app_paths.backends_file()

    @staticmethod
    def _legacy_cache_path() -> str:
        """The old `~/.cache/REAL-Video-Enhancer/backends.json`, for fallback reads only."""
        return app_paths.legacy_backends_file()

    @staticmethod
    def _filter_output(output: str) -> str:
        # hack to filter out bad find
        new_out = ""
        for word in output.split(" "):
            if "objc" in word:
                continue
            if "[Torch-TensorRT]" in word:
                continue
            new_out += word + " "
        return new_out

    @staticmethod
    def _parse_backends(filtered_output: str):
        import ast

        marker = "Available Backends:"
        marker_index = filtered_output.rfind(marker)
        tail = filtered_output[marker_index + len(marker):] if marker_index >= 0 else filtered_output
        start = tail.find("[")
        end = tail.find("]", start + 1) + 1 if start >= 0 else 0
        if start < 0 or end <= start:
            return []
        # literal_eval keeps the old list-parsing compatibility without executing backend text.
        try:
            parsed = ast.literal_eval(tail[start:end])
        except (ValueError, SyntaxError, TypeError):
            return []
        if not isinstance(parsed, (list, tuple)):
            return []
        return [item for item in parsed if isinstance(item, str)]

    @staticmethod
    def _aggregate_outputs(raw_outputs):
        """Merge per-root probe reports into one UI-compatible report and deduplicated token list."""
        combined_backends = []
        seen_backends = set()
        lines = []
        seen_lines = set()
        half_precision = []
        for raw in raw_outputs:
            filtered = BackendHandler._filter_output(raw)
            for token in BackendHandler._parse_backends(filtered):
                if token not in seen_backends:
                    seen_backends.add(token)
                    combined_backends.append(token)
            for raw_line in filtered.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                lowered = line.lower()
                if lowered.startswith("available backends:"):
                    continue
                if lowered.startswith("half precision support:"):
                    half_precision.append(line.split(":", 1)[1].strip().lower() == "true")
                    continue
                if line in seen_lines:
                    continue
                seen_lines.add(line)
                lines.append(line)
        if half_precision:
            lines.append(f"Half precision support: {'True' if any(half_precision) else 'False'}")
        lines.append("Available Backends: " + str(combined_backends))
        return combined_backends, "\n".join(lines)

    @staticmethod
    def _manifest_path(app_root=None) -> str:
        import sys

        from .runtime.manifest import resolve_manifest_path

        root = app_root if app_root is not None else CWD
        candidate = resolve_manifest_path(root)
        if os.path.isfile(candidate):
            return candidate
        if getattr(sys, "_MEIPASS", None):
            fallback = resolve_manifest_path()
            if os.path.isfile(fallback):
                return fallback
        return candidate

    @staticmethod
    def _load_runtime_state(app_root, manifest_path, python_executable):
        from .runtime.manifest import ManifestError, load_manifest
        from .runtime.manager import RuntimeManager

        try:
            manifest = load_manifest(manifest_path)
            manager = RuntimeManager(
                app_root=app_root,
                manifest=manifest,
                python_executable=python_executable,
            )
            status = manager.status()
        except (ManifestError, OSError, ValueError, TypeError):
            return None, None
        return manifest, status

    @staticmethod
    def _has_uncovered_legacy_installs(manifest, status) -> bool:
        if status is None or not status.legacy_installs:
            return False
        from .runtime.verify import distribution_name_from_pin

        installed_channel_ids = set(status.channel_ids)
        installed_stack_ids = set(status.stack_ids)
        covered = set()
        for channel in manifest.channels:
            if channel.id in installed_channel_ids:
                covered.update(distribution_name_from_pin(pin) for pin in channel.pins)
        for stack in manifest.stacks:
            if stack.id in installed_stack_ids:
                covered.update(distribution_name_from_pin(pin) for pin in stack.pins)
        return any(install.name not in covered for install in status.legacy_installs)

    @staticmethod
    def _stack_flavor(entry, installed):
        parts = []
        if entry is not None:
            parts.extend([entry.id, entry.install_dir, *entry.provides])
        parts.extend([installed.id, installed.install_dir])
        text = " ".join(str(part).lower() for part in parts if part)
        if "rtx" in text:
            return "rtx"
        if "standard" in text:
            return "standard"
        return None

    @staticmethod
    def _probe_plan():
        app_root = CWD
        backend_script = os.path.join(BACKEND_PATH, "rve-backend.py")
        base_argv = [
            PYTHON_EXECUTABLE_PATH,
            "-W",
            "ignore",
            backend_script,
            "--list_backends",
        ]
        manifest_path = BackendHandler._manifest_path(app_root)
        manifest, status = BackendHandler._load_runtime_state(
            app_root, manifest_path, PYTHON_EXECUTABLE_PATH
        )
        if manifest is None or status is None:
            return [{"kind": "legacy", "id": "legacy", "argv": base_argv, "env": None}]

        probes = []
        installed_channel_ids = set(status.channel_ids)
        for installed in status.installed_channels:
            probes.append({
                "kind": "channel",
                "id": installed.id,
                "argv": [*base_argv, "--runtime-channel", installed.id, "--cwd", app_root],
                "env": None,
            })
        for installed in status.installed_stacks:
            required = installed.requires_channel
            if not required or required not in installed_channel_ids:
                continue
            flavor = BackendHandler._stack_flavor(manifest.stack(installed.id), installed)
            env = None
            if flavor is not None:
                env = dict(os.environ)
                env["RVE_TRT_FLAVOR"] = flavor
            probes.append({
                "kind": "stack",
                "id": installed.id,
                "argv": [*base_argv, "--runtime-channel", required, "--cwd", app_root],
                "env": env,
            })
        if BackendHandler._has_uncovered_legacy_installs(manifest, status):
            probes.append({"kind": "legacy", "id": "legacy", "argv": base_argv, "env": None})
        return probes

    @staticmethod
    def _path_stamp(path: str) -> str:
        try:
            stat = os.stat(path)
            return f"{stat.st_mtime_ns}:{stat.st_size}"
        except OSError:
            return "missing"

    @staticmethod
    def _file_content_digest(path: str) -> str:
        try:
            import hashlib

            with open(path, "rb") as handle:
                return hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            return "missing"

    @staticmethod
    def _manifest_stamp(app_root=None) -> str:
        from .runtime.manifest import ManifestError, load_manifest, manifest_digest

        path = BackendHandler._manifest_path(app_root)
        digest = "invalid"
        lock_parts = []
        try:
            manifest = load_manifest(path)
            digest = manifest_digest(manifest)
            lock_paths = set()
            for entry in (*manifest.channels, *manifest.stacks):
                lock_paths.update(entry.locks.values())
            for relative in sorted(lock_paths):
                full = os.path.join(manifest.root_dir, *relative.split("/"))
                lock_parts.append(f"{relative}:{BackendHandler._path_stamp(full)}")
        except (ManifestError, OSError, ValueError, TypeError):
            digest = "missing" if not os.path.isfile(path) else "invalid"
        parts = [
            BackendHandler._path_stamp(path),
            BackendHandler._file_content_digest(path),
            digest,
            *lock_parts,
        ]
        return "|".join(parts)

    @staticmethod
    def _backend_stamp() -> str:
        """What the cached backend list depends on: entry point, interpreter, manifest and installed roots.

        The portable interpreter's mtime/size do not change when `pip install torch` finishes, so a probe
        cached while the backend deps were still being installed used to stay "no backends" forever.

        The interpreter lives at `<prefix>/bin/python3` on POSIX and `<prefix>/python.exe` on Windows,
        so the packages sit under the PREFIX, not beside `bin`: the old `dirname(PYTHON_EXECUTABLE_PATH)`
        made the site-packages entry `.../bin/lib/...` and the stamp recorded "missing" forever. That is
        why an uninstall kept reading `backends.json` with the old PyTorch/TensorRT report and the UI kept
        saying everything was installed (measured 2026-12-22). TensorRT stacks install with
        `--target <app>/vendor`, outside site-packages, so the vendor roots are part of the stamp too.
        Manifest-backed roots add the manifest content/digest and every `runtime.json` marker/root stamp.
        """
        parts = [
            BackendHandler._path_stamp(os.path.join(BACKEND_PATH, "rve-backend.py")),
            BackendHandler._path_stamp(PYTHON_EXECUTABLE_PATH),
            BackendHandler._manifest_stamp(),
        ]
        prefix = os.path.dirname(PYTHON_EXECUTABLE_PATH)
        if os.path.basename(prefix).lower() in ("bin", "scripts"):
            prefix = os.path.dirname(prefix)
        site_packages = [os.path.join(prefix, "Lib", "site-packages")]
        lib_dir = os.path.join(prefix, "lib")
        if os.path.isdir(lib_dir):
            try:
                site_packages += [
                    os.path.join(lib_dir, name, "site-packages")
                    for name in os.listdir(lib_dir)
                    if name.startswith("python")
                ]
            except OSError:
                pass
        for path in site_packages:
            parts.append(BackendHandler._path_stamp(path))
        vendor = os.path.join(CWD, "vendor")
        parts.append(BackendHandler._path_stamp(vendor))
        try:
            for name in sorted(os.listdir(vendor)):
                path = os.path.join(vendor, name)
                parts.append(
                    f"{name}:{BackendHandler._path_stamp(path)}:"
                    f"{BackendHandler._path_stamp(os.path.join(path, 'runtime.json'))}"
                )
        except OSError:
            pass
        runtimes = os.path.join(CWD, "runtimes")
        parts.append(BackendHandler._path_stamp(runtimes))
        try:
            for name in sorted(os.listdir(runtimes)):
                path = os.path.join(runtimes, name)
                parts.append(
                    f"runtime:{name}:{BackendHandler._path_stamp(path)}:"
                    f"{BackendHandler._path_stamp(os.path.join(path, 'runtime.json'))}"
                )
        except OSError:
            pass
        return "|".join(parts)

    @staticmethod
    def _read_backends_cache(path: str, stamp: str):
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            backends = data.get("backends")
            # An EMPTY list is a failed/early probe, not a verdict: backend deps may still be installing.
            # Keep re-probing until the backend actually reports something (a real miss costs one probe).
            if data.get("stamp") == stamp and isinstance(backends, list) and backends:
                return backends, data.get("output", "")
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def _write_backends_cache(path: str, stamp: str, backends: list, output: str) -> None:
        try:
            app_paths.ensure_parent(path)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"stamp": stamp, "backends": backends, "output": output}, handle)
        except OSError:
            pass
