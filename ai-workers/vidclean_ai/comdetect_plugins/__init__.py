"""
Plugin-Based Commercial Detection & Resolution API.

Each logical stage of commercial detection is an independent, versioned plugin:
  - Detectors (`kind="detector"`): read video/audio/templates/DB and emit structured
    `DetectorReport` evidence objects (`interval`, `edge`, or `track`). Detectors NEVER
    decide final cuts on their own.
  - Resolvers (`kind="resolver"`): read all detector reports (live or persisted in SQLite),
    reconcile agreements/disagreements using precision & historical reviewed accuracy,
    and produce final breaks + review flags.

Plugins are discovered dynamically from `builtins/` and optional external drop-in
directories (`VIDCLEAN_COMDETECT_PLUGIN_DIR`) and can be reloaded without rebuilding
or restarting the application.
"""

from .api import (
    BaseDetectorPlugin,
    BaseResolverPlugin,
    DetectorContext,
    DetectorReport,
    PluginDescriptor,
)
from .registry import ComdetectPluginRegistry, get_comdetect_registry

__all__ = [
    "BaseDetectorPlugin",
    "BaseResolverPlugin",
    "ComdetectPluginRegistry",
    "DetectorContext",
    "DetectorReport",
    "PluginDescriptor",
    "get_comdetect_registry",
]
