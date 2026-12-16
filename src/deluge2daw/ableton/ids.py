"""Pointee ID allocation, subtree renumbering, and sibling Id helpers for Ableton Live XML."""

from __future__ import annotations

import xml.etree.ElementTree as ET

_POINTEE_EXACT_TAGS: frozenset[str] = frozenset({"Pointee"})
_POINTEE_PREFIXES: tuple[str, ...] = ("ControllerTargets.",)
# Tags ending in "Target" that carry non-pointee `Value` attributes rather than integer `Id`s:
_NON_POINTEE_TARGET_TAGS: frozenset[str] = frozenset({"Target", "EnvelopeTarget", "KeyNoteTarget"})


def is_pointee_tag(tag: str) -> bool:
    """Return True if an XML tag represents an Ableton pointee with a global integer `Id`."""
    if tag in _POINTEE_EXACT_TAGS:
        return True
    if tag.startswith(_POINTEE_PREFIXES):
        return True
    if tag.endswith("Target") and tag not in _NON_POINTEE_TARGET_TAGS:
        return True
    return False


def is_pointee_element(elem: ET.Element) -> bool:
    """Return True if `elem` is a pointee element carrying an integer `Id` attribute."""
    return is_pointee_tag(elem.tag) and "Id" in elem.attrib


def _parse_int_attr(elem: ET.Element, attr: str) -> int | None:
    raw = elem.attrib.get(attr)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def max_existing_pointee_id(live_set: ET.Element) -> int:
    """Return the highest integer pointee `Id` found inside `live_set` (or 0 if none)."""
    highest = 0
    for elem in live_set.iter():
        if is_pointee_element(elem):
            val = _parse_int_attr(elem, "Id")
            if val is not None and val > highest:
                highest = val
    return highest


def max_sibling_id(parent: ET.Element | None, child_tag: str | None = None) -> int:
    """Return the highest integer `Id` attribute among direct children of `parent` (or -1 if none)."""
    if parent is None:
        return -1
    highest = -1
    for child in parent:
        if child_tag is not None and child.tag != child_tag:
            continue
        val = _parse_int_attr(child, "Id")
        if val is not None and val > highest:
            highest = val
    return highest


def next_sibling_id(parent: ET.Element | None, child_tag: str | None = None) -> int:
    """Return the next free integer sibling `Id` (0 if no children have `Id`)."""
    highest = max_sibling_id(parent, child_tag=child_tag)
    return 0 if highest < 0 else highest + 1


def assign_sequential_sibling_ids(
    parent: ET.Element,
    child_tag: str | None = None,
    *,
    start: int = 0,
) -> int:
    """Assign sequential `Id="start", start+1, ...` across direct children; return next free Id."""
    idx = start
    for child in parent:
        if child_tag is not None and child.tag != child_tag:
            continue
        child.set("Id", str(idx))
        idx += 1
    return idx


class PointeeAllocator:
    """Global integer pointee ID allocator synchronized with `<LiveSet><NextPointeeId>`."""

    def __init__(self, live_set: ET.Element | None = None, *, next_id: int = 1) -> None:
        self._live_set = live_set
        if live_set is not None:
            next_elem = live_set.find("NextPointeeId")
            declared = _parse_int_attr(next_elem, "Value") if next_elem is not None else None
            scan_next = max_existing_pointee_id(live_set) + 1
            self._next_id = max(1, declared or 1, scan_next)
            self.sync_next_pointee_id()
        else:
            self._next_id = max(1, int(next_id))

    @property
    def next_id(self) -> int:
        """Next pointee ID that will be allocated (always strictly > all allocated IDs)."""
        return self._next_id

    def allocate(self) -> int:
        """Allocate and return a fresh globally unique pointee ID."""
        allocated = self._next_id
        self._next_id += 1
        return allocated

    def sync_next_pointee_id(self, live_set: ET.Element | None = None) -> int:
        """Update `<NextPointeeId Value="..."/>` on `live_set` (or bound LiveSet) and return it."""
        target = live_set if live_set is not None else self._live_set
        if target is None:
            return self._next_id
        next_elem = target.find("NextPointeeId")
        if next_elem is None:
            next_elem = ET.Element("NextPointeeId")
            target.insert(0, next_elem)
        next_elem.set("Value", str(self._next_id))
        return self._next_id

    def renumber_subtree(self, elem: ET.Element) -> dict[int, int]:
        """Reassign all pointee `Id`s in `elem` and rewrite internal `<PointeeId Value="..."/>` refs.

        Returns the `old_id -> new_id` mapping applied within `elem`. If `self._live_set` is bound,
        updates `NextPointeeId/@Value` immediately.
        """
        id_map: dict[int, int] = {}
        for node in elem.iter():
            if is_pointee_element(node):
                old_id = _parse_int_attr(node, "Id")
                new_id = self.allocate()
                if old_id is not None and old_id not in id_map:
                    id_map[old_id] = new_id
                node.set("Id", str(new_id))

        if id_map:
            for ref in elem.iter("PointeeId"):
                old_ref = _parse_int_attr(ref, "Value")
                if old_ref is not None and old_ref in id_map:
                    ref.set("Value", str(id_map[old_ref]))

        self.sync_next_pointee_id()
        return id_map
