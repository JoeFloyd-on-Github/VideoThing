"""
Strict SemVer Backwards-Compatibility Contract Auditor (Req #3).

Verifies across ALL VidClean plugin families (`media_processor` C++/CUDA `.so` plugins,
`analyzer_detector` and `resolver` Python plugins) that:
  - Any two plugins sharing `(id, major_version)` preserve full backwards compatibility:
    1. No parameter declared in an older minor version is removed or renamed.
    2. Parameter types remain compatible (`float` may widen `int`, never narrow or flip to string/bool).
    3. Numeric `[min, max]` ranges never narrow (old valid configs remain valid!).
    4. Category / kind / ABI version never breaks or downgrades within the same major version.
  - Breaking changes MUST bump the major version (`v1.x -> v2.0.0`).
"""

from __future__ import annotations

from typing import Any


def parse_semver(version: str) -> tuple[int, int, int]:
    parts: list[int] = []
    for piece in str(version or "1.0.0").split(".")[:3]:
        digits = ""
        for ch in piece:
            if ch.isdigit():
                digits += ch
            else:
                break
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def _compatible_param_type(old_t: str, new_t: str) -> bool:
    ot = str(old_t or "").lower()
    nt = str(new_t or "").lower()
    if not ot or not nt or ot == nt:
        return True
    # Widening int -> float/number is backwards compatible
    if ot in ("int", "integer") and nt in ("float", "number"):
        return True
    if ot in ("float", "number") and nt in ("float", "number"):
        return True
    return False


def audit_plugin_descriptors(descriptors: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Validate SemVer major-version backwards compatibility across a list of plugin descriptors.
    Each descriptor should provide: `id`, `version`, optional `family`/`kind`/`category`,
    `abi_version`, and `params_schema`.
    """
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for d in descriptors:
        pid = str(d.get("id") or d.get("plugin_id") or "")
        ver = str(d.get("version") or "1.0.0")
        fam = str(d.get("family") or d.get("kind") or "media_processor")
        if not pid:
            continue
        maj = parse_semver(ver)[0]
        grouped.setdefault((fam, pid, maj), []).append(d)

    violations: list[dict[str, Any]] = []
    checked_pairs = 0

    for (fam, pid, maj), items in sorted(grouped.items()):
        items_sorted = sorted(items, key=lambda x: parse_semver(str(x.get("version") or "1.0.0")))
        for i in range(len(items_sorted) - 1):
            older = items_sorted[i]
            newer = items_sorted[i + 1]
            old_v = str(older.get("version") or "1.0.0")
            new_v = str(newer.get("version") or "1.0.0")
            if old_v == new_v:
                continue
            checked_pairs += 1

            old_cat = str(older.get("category") or older.get("kind") or "")
            new_cat = str(newer.get("category") or newer.get("kind") or "")
            if old_cat and new_cat and old_cat != new_cat:
                violations.append({
                    "family": fam,
                    "plugin_id": pid,
                    "major_version": maj,
                    "older_version": old_v,
                    "newer_version": new_v,
                    "rule": "category_changed",
                    "message": f"Category/kind changed within v{maj}.x ({old_cat} -> {new_cat})",
                })

            old_abi = int(older.get("abi_version", 1))
            new_abi = int(newer.get("abi_version", 1))
            if new_abi < old_abi:
                violations.append({
                    "family": fam,
                    "plugin_id": pid,
                    "major_version": maj,
                    "older_version": old_v,
                    "newer_version": new_v,
                    "rule": "abi_downgraded",
                    "message": f"ABI version downgraded within v{maj}.x ({old_abi} -> {new_abi})",
                })

            old_params = older.get("params_schema") or []
            new_params = newer.get("params_schema") or []
            new_map: dict[str, dict[str, Any]] = {}
            for np in new_params:
                if isinstance(np, dict):
                    k = str(np.get("key") or np.get("name") or "")
                    if k:
                        new_map[k] = np

            for op in old_params:
                if not isinstance(op, dict):
                    continue
                k = str(op.get("key") or op.get("name") or "")
                if not k:
                    continue
                if k not in new_map:
                    violations.append({
                        "family": fam,
                        "plugin_id": pid,
                        "major_version": maj,
                        "older_version": old_v,
                        "newer_version": new_v,
                        "param": k,
                        "rule": "param_removed",
                        "message": f"Parameter '{k}' removed in {pid}@{new_v} without major version bump",
                    })
                    continue
                np = new_map[k]
                if not _compatible_param_type(str(op.get("type", "")), str(np.get("type", ""))):
                    violations.append({
                        "family": fam,
                        "plugin_id": pid,
                        "major_version": maj,
                        "older_version": old_v,
                        "newer_version": new_v,
                        "param": k,
                        "rule": "param_type_changed",
                        "message": f"Parameter '{k}' type incompatible ({op.get('type')} -> {np.get('type')})",
                    })
                # Numeric bounds must not narrow
                if op.get("min") is not None and np.get("min") is not None:
                    if float(np["min"]) > float(op["min"]) + 1e-9:
                        violations.append({
                            "family": fam,
                            "plugin_id": pid,
                            "major_version": maj,
                            "older_version": old_v,
                            "newer_version": new_v,
                            "param": k,
                            "rule": "param_range_narrowed",
                            "message": f"Parameter '{k}' min raised ({op['min']} -> {np['min']})",
                        })
                if op.get("max") is not None and np.get("max") is not None:
                    if float(np["max"]) < float(op["max"]) - 1e-9:
                        violations.append({
                            "family": fam,
                            "plugin_id": pid,
                            "major_version": maj,
                            "older_version": old_v,
                            "newer_version": new_v,
                            "param": k,
                            "rule": "param_range_narrowed",
                            "message": f"Parameter '{k}' max lowered ({op['max']} -> {np['max']})",
                        })

    return {
        "ok": len(violations) == 0,
        "checked_pairs": checked_pairs,
        "total_plugins": len(descriptors),
        "violations": violations,
    }


def audit_all_installed_plugins(db: Any = None) -> dict[str, Any]:
    """Discover all C++/CUDA + Python plugins, sync `plugin_catalog` in SQLite, and audit SemVer."""
    from .comdetect_plugins.registry import get_comdetect_registry
    from .gpu_store import GpuVideoStore

    all_descs: list[dict[str, Any]] = []

    store = GpuVideoStore.instance()
    if store.available:
        for p in store.list_plugins():
            d = dict(p)
            d.setdefault("family", "media_processor")
            all_descs.append(d)

    reg = get_comdetect_registry()
    for d in reg.list_plugins():
        entry = dict(d)
        entry["family"] = "resolver" if entry.get("kind") == "resolver" else "analyzer_detector"
        entry.setdefault("abi_version", 2)
        all_descs.append(entry)

    try:
        from .diagnostic_taps import get_diagnostic_tap_registry
        for d in get_diagnostic_tap_registry().list_plugins():
            all_descs.append(dict(d))
    except Exception:
        pass

    if db is not None and hasattr(db, "upsert_plugin_catalog"):
        try:
            db.upsert_plugin_catalog(all_descs)
        except Exception:
            pass

    audit = audit_plugin_descriptors(all_descs)
    audit["cpp_audit"] = store.audit_plugin_semver() if store.available else {"ok": True, "checked_pairs": 0}
    audit["ok"] = bool(audit["ok"]) and bool(audit["cpp_audit"].get("ok", True))
    return audit
