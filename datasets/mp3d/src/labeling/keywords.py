# src/labeling/keywords.py
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Union, Sequence, Any

TOKEN_RE = re.compile(r"[a-z0-9]+")


def parse_csv_tokens(x: Any) -> List[str]:
    """
    Accept:
      - "a,b,c" (string)
      - ["a","b","c"] (list/tuple/set)
      - None
    Return: normalized tokens (lower, stripped), empties removed.
    """
    if x is None:
        return []
    # YAML may load as list
    if isinstance(x, (list, tuple, set)):
        out: List[str] = []
        for v in x:
            if v is None:
                continue
            s = str(v).strip().lower()
            if s:
                out.append(s)
        return out
    # otherwise treat as string CSV
    s = str(x)
    return [t.strip().lower() for t in s.split(",") if t.strip()]


def label_tokens(label: str) -> List[str]:
    return TOKEN_RE.findall((label or "").lower())


def match_label_by_tokens(label: str, include_tokens: List[str], exclude_tokens: List[str]) -> bool:
    """
    Token-based:
      - if any exclude token exists -> False
      - else if any include token exists -> True
      - else False
    """
    toks = set(label_tokens(label))
    if exclude_tokens and any(t in toks for t in exclude_tokens):
        return False
    return any(t in toks for t in include_tokens)


@dataclass
class KeywordRules:
    walkable_include: List[str]
    walkable_exclude: List[str]
    level_filter_tokens: List[str]

    def is_walkable_label(self, label: str) -> bool:
        return match_label_by_tokens(label, self.walkable_include, self.walkable_exclude)

    def is_level_filtered_label(self, label: str) -> bool:
        toks = set(label_tokens(label))
        return any(t in toks for t in self.level_filter_tokens)
