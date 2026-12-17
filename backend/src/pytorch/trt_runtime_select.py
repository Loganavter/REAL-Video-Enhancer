"""Select the TensorRT stack once, immediately before importing its runtime.

Pure stdlib: no torch / torch_tensorrt / tensorrt import lives here. The backend entry
point can resolve an explicit pin or ``fast``/``best`` at process start, but
``--preflight auto`` needs the model architecture, padded dimensions, frame count and
the model directory's engine cache to choose between the two stacks. Both stacks still
share the ``torch`` install, so the model loader can inspect all of that first and call
:func:`ensure_runtime_flavor` before any code does ``import torch_tensorrt``.
"""

from __future__ import annotations

import os
from typing import Callable, Mapping

from .preflight import candidate_flavors, resolve_preflight
from .trt_engine_cache import EngineIdentity, cached_engine_flavors
from .trt_flavor import (
    FLAVOR_AUTO,
    FLAVORS,
    TrtFlavorDecision,
    activate_flavor,
    active_decision,
    available_flavors,
    bootstrap_flavor,
    bootstrap_vendor_root,
    flavor_deferred,
    normalize_flavor,
    stack_versions,
)

IdentityForFlavor = Callable[[str, str, str], EngineIdentity | tuple[EngineIdentity, ...] | None]


def ensure_runtime_flavor(
    preflight: object = "auto",
    *,
    arch_name: str | None,
    params: int | None,
    width: int | None,
    height: int | None,
    frames: int | None,
    cache_dir: str | os.PathLike | None = None,
    identity_factory: IdentityForFlavor | None = None,
    app_root: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> TrtFlavorDecision:
    """Ensure one vendor root is active before torch_tensorrt/tensorrt are imported.

    * an explicit ``RVE_TRT_FLAVOR`` pin, ``fast``/``best`` or an already-recorded
      decision returns that decision (bootstrapping the root if needed);
    * ``auto`` with one installed stack selects it immediately;
    * ``auto`` with both stacks installed computes compatible cached engine flavors
      from the vendor roots' dist-info metadata and the capability estimate, picks the
      flavor with :func:`resolve_preflight`, and activates it once.
    """
    environ = os.environ if env is None else env
    active = active_decision()
    if active is not None:
        bootstrap_vendor_root(active.resolved, app_root)
        return active

    if not flavor_deferred(preflight, app_root=app_root, env=env):
        return bootstrap_flavor(preflight=preflight, app_root=app_root, env=env)

    installed = available_flavors(app_root)
    selectable = candidate_flavors(installed_flavors=installed, pinned_flavor=None)
    cached_flavors: tuple[str, ...] = ()
    if cache_dir is not None and identity_factory is not None:
        cached_identities: dict[str, EngineIdentity | tuple[EngineIdentity, ...]] = {}
        for flavor in selectable:
            tensorrt_version, torch_tensorrt_version = stack_versions(flavor, app_root)
            if not tensorrt_version or not torch_tensorrt_version:
                continue
            identities = identity_factory(flavor, tensorrt_version, torch_tensorrt_version)
            if identities is not None:
                cached_identities[flavor] = identities
        cached_flavors = cached_engine_flavors(cache_dir, cached_identities)

    decision = resolve_preflight(
        preflight,
        arch_name=arch_name,
        params=params,
        width=width,
        height=height,
        frames=frames,
        available_flavors=selectable,
        cached_flavors=cached_flavors,
        pinned_flavor=None,
    )
    chosen = decision.flavor or selectable[0]
    pin = normalize_flavor(environ.get("RVE_TRT_FLAVOR", FLAVOR_AUTO))
    # Defensive: a pinned value is handled by the non-deferred branch above.
    requested = pin if pin in FLAVORS else chosen
    return activate_flavor(
        chosen,
        requested=requested,
        reason=decision.reason,
        app_root=app_root,
    )


__all__ = ["IdentityForFlavor", "ensure_runtime_flavor"]
