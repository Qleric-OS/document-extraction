"""Pluckable layout: sentences, sections, windows. stdlib only."""
from __future__ import annotations

from .kv import find_kv
from .sections import find_section
from .sentences import _sentences, split_sentences
from .tree import SectionNode, build_tree, find_node_by_id, iter_nodes
from .types import SECTION_DEFAULTS, FieldAnchors
from .windows import candidates

__all__ = ["FieldAnchors", "SECTION_DEFAULTS", "SectionNode", "_sentences",
           "build_tree", "candidates", "find_kv", "find_node_by_id", "find_section",
           "iter_nodes", "split_sentences"]
