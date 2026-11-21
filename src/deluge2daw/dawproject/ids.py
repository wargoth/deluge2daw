"""Deterministic `xs:ID` / `xs:IDREF` allocator and target lookup table for DAWproject XML."""

from __future__ import annotations

import re

XS_ID_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_INVALID_CHARS_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9_.-]+")


def is_valid_xs_id(value: str) -> bool:
    """Return True if `value` is a valid XML `xs:ID` (`^[A-Za-z_][A-Za-z0-9_.-]*$`)."""
    return bool(XS_ID_PATTERN.match(value))


def sanitize_xs_id(raw: str, prefix: str = "id") -> str:
    """Sanitize an arbitrary string into a valid `xs:ID` token."""
    safe_prefix = _INVALID_CHARS_RE.sub("_", (prefix or "id").strip())
    if not safe_prefix or not (safe_prefix[0].isalpha() or safe_prefix[0] == "_"):
        safe_prefix = f"id_{safe_prefix}" if safe_prefix else "id"

    cleaned = _INVALID_CHARS_RE.sub("_", (raw or "").strip())
    if not cleaned:
        return safe_prefix
    if not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"{safe_prefix}_{cleaned}"
    return cleaned


class IdAllocator:
    """Collision-free, deterministic `xs:ID` allocator and `xs:IDREF` target registry."""

    def __init__(self) -> None:
        self._allocated: list[str] = []
        self._allocated_set: set[str] = set()
        self._kind_by_id: dict[str, str] = {}
        self._unit_by_param_id: dict[str, str] = {}
        self._targets: dict[tuple[str, str], str] = {}
        self._collision_counters: dict[str, int] = {}

    @property
    def all_ids(self) -> tuple[str, ...]:
        """Return all allocated `xs:ID` values in deterministic registration order."""
        return tuple(self._allocated)

    def has_id(self, xs_id: str) -> bool:
        """Return True if `xs_id` has been allocated."""
        return xs_id in self._allocated_set

    def get_kind(self, xs_id: str) -> str | None:
        """Return the registered kind (e.g. `'track'`, `'channel'`, `'parameter'`) for `xs_id`."""
        return self._kind_by_id.get(xs_id)

    def get_param_unit(self, param_id: str) -> str | None:
        """Return the registered DAWproject `unit` for a parameter `xs:ID`."""
        return self._unit_by_param_id.get(param_id)

    def register(
        self,
        xs_id: str,
        kind: str = "generic",
        *,
        scope: str | None = None,
        key: str | None = None,
        unit: str | None = None,
    ) -> str:
        """Strictly register `xs_id`, raising `ValueError` if invalid or already in use."""
        if not is_valid_xs_id(xs_id):
            raise ValueError(f"Invalid xs:ID {xs_id!r}; must match {XS_ID_PATTERN.pattern}")
        if xs_id in self._allocated_set:
            raise ValueError(f"Duplicate xs:ID registration: {xs_id!r}")
        self._record(xs_id, kind=kind, scope=scope, key=key, unit=unit)
        return xs_id

    def allocate(
        self,
        candidate: str,
        kind: str = "generic",
        *,
        scope: str | None = None,
        key: str | None = None,
        unit: str | None = None,
    ) -> str:
        """Allocate a collision-free `xs:ID` derived deterministically from `candidate`."""
        base = sanitize_xs_id(candidate, prefix=kind or "id")
        xs_id = base
        if xs_id in self._allocated_set:
            seq = self._collision_counters.get(base, 2)
            while f"{base}_{seq}" in self._allocated_set:
                seq += 1
            xs_id = f"{base}_{seq}"
            self._collision_counters[base] = seq + 1
        self._record(xs_id, kind=kind, scope=scope, key=key, unit=unit)
        return xs_id

    def get_or_allocate(
        self,
        scope: str,
        key: str,
        candidate: str | None = None,
        *,
        kind: str = "generic",
        unit: str | None = None,
    ) -> str:
        """Return the existing `xs:ID` for `(scope, key)` or allocate a new one."""
        target_key = (scope, key)
        existing = self._targets.get(target_key)
        if existing is not None:
            if unit is not None and existing not in self._unit_by_param_id:
                self._unit_by_param_id[existing] = unit
            return existing
        raw_cand = candidate if candidate is not None else f"{scope}_{key}"
        return self.allocate(raw_cand, kind=kind, scope=scope, key=key, unit=unit)

    def resolve(self, xs_id: str, expected_kind: str | None = None) -> str:
        """Verify that `xs_id` is registered (and matches `expected_kind` if given) for `xs:IDREF` emission."""
        if xs_id not in self._allocated_set:
            raise KeyError(f"Dangling xs:IDREF {xs_id!r}: not registered in IdAllocator")
        if expected_kind is not None:
            actual_kind = self._kind_by_id.get(xs_id)
            if actual_kind != expected_kind:
                raise ValueError(
                    f"xs:IDREF {xs_id!r} has kind {actual_kind!r}, expected {expected_kind!r}"
                )
        return xs_id

    def resolve_target(
        self,
        scope: str,
        key: str,
        expected_kind: str | None = None,
    ) -> str:
        """Look up `(scope, key)` in the target registry and validate the resulting `xs:IDREF`."""
        target_key = (scope, key)
        if target_key not in self._targets:
            raise KeyError(f"Unregistered target reference ({scope!r}, {key!r})")
        return self.resolve(self._targets[target_key], expected_kind=expected_kind)

    def track_id(self, track_key: str | int) -> str:
        """Get or allocate a `<Track id="...">` for `track_key`."""
        key_str = f"t{track_key}" if isinstance(track_key, int) else str(track_key)
        return self.get_or_allocate("track", key_str, candidate=key_str, kind="track")

    def channel_id(self, track_key: str | int) -> str:
        """Get or allocate a `<Channel id="...">` for `track_key`."""
        key_str = f"t{track_key}" if isinstance(track_key, int) else str(track_key)
        cand = f"{key_str}_ch" if not key_str.endswith("_ch") else key_str
        return self.get_or_allocate("channel", key_str, candidate=cand, kind="channel")

    def param_id(
        self,
        owner_key: str,
        param_name: str,
        unit: str | None = None,
        candidate: str | None = None,
    ) -> str:
        """Get or allocate a parameter `<... id="...">` for `(owner_key, param_name)`."""
        composite_key = f"{owner_key}:{param_name}"
        cand = candidate if candidate is not None else f"{owner_key}_{param_name}"
        return self.get_or_allocate(
            "parameter",
            composite_key,
            candidate=cand,
            kind="parameter",
            unit=unit,
        )

    def scene_id(self, scene_key: str | int) -> str:
        """Get or allocate a `<Scene id="...">` for `scene_key`."""
        key_str = f"sc{scene_key}" if isinstance(scene_key, int) else str(scene_key)
        return self.get_or_allocate("scene", key_str, candidate=key_str, kind="scene")

    def _record(
        self,
        xs_id: str,
        *,
        kind: str,
        scope: str | None,
        key: str | None,
        unit: str | None,
    ) -> None:
        self._allocated.append(xs_id)
        self._allocated_set.add(xs_id)
        self._kind_by_id[xs_id] = kind
        if unit is not None:
            self._unit_by_param_id[xs_id] = unit
        if scope is not None and key is not None:
            self._targets[(scope, key)] = xs_id
