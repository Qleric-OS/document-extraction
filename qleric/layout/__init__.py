"""Pluckable layout: sentences, sections, windows. stdlib only."""
from __future__ import annotations

from .kv import find_kv
from .reading import block_in_rects, classify_layout, order_blocks
from .sections import find_section
from .sentences import _sentences, split_sentences
from .tree import SectionNode, build_tree, find_node_by_id, find_node_for_span, iter_nodes
from .types import SECTION_DEFAULTS, FieldAnchors
from .windows import candidates

__all__ = ["FieldAnchors", "SECTION_DEFAULTS", "SectionNode", "_sentences",
           "block_in_rects", "build_tree", "candidates", "classify_layout",
           "find_kv", "find_node_by_id", "find_node_for_span", "find_section",
           "iter_nodes", "order_blocks", "split_sentences"]
