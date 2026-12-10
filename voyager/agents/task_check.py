"""A game-measured check that can overrule the critic's "success" (VOYAGER_CRITIC_CHECK).

The critic is the model under test, and even with the changes since the task started
in front of it (VOYAGER_CRITIC_DELTA) it sometimes judges from the inventory total:
"I have 7 coal, so I mined 4 coal ore" when this task added none. This check only
says "fail" when the game shows the task did nothing:

  Mine/Collect/Gather/Obtain/Chop/Get N <item>   none of the item, or of what the block drops
                                                 (minecraft-data 1.19), was gained
  Craft N <item>                                 none of the item was gained
  Smelt/Cook N <item>                            none of the smelted product was gained
  Dig down ...                                   the bot did not move down at all

"Gained" counts only increases (using up some logs while mining others is not a loss),
and the task fails only if nothing was gained both since the task started and since this
attempt started (an earlier attempt may have lost items, e.g. by dying). The check never
turns a failure into a success, and returns None (the critic alone decides) for a task it
cannot read: an unknown or ambiguous item name, a compound task ("... and craft ..."),
a block with no fixed drop. A partial result (fewer than N) is also left to the critic.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Set

from voyager.agents.lesson_check import _NODE_MODULES, LessonChecker

# drops minecraft-data does not list (random) or that do the same job, added to its list
_EXTRA_DROPS: Dict[str, Set[str]] = {
    "stone": {"stone", "deepslate", "cobbled_deepslate"},  # below y=0 "stone" is deepslate
    "cobblestone": {"stone", "deepslate", "cobbled_deepslate"},
    "deepslate": {"deepslate"},
    "cobbled_deepslate": {"deepslate"},
    "gravel": {"flint"},
}
# smelting input -> product
_SMELT: Dict[str, str] = {
    "raw_iron": "iron_ingot", "iron_ore": "iron_ingot", "deepslate_iron_ore": "iron_ingot",
    "raw_gold": "gold_ingot", "gold_ore": "gold_ingot", "deepslate_gold_ore": "gold_ingot",
    "raw_copper": "copper_ingot", "copper_ore": "copper_ingot", "deepslate_copper_ore": "copper_ingot",
    "sand": "glass", "cobblestone": "stone", "stone": "smooth_stone", "clay_ball": "brick",
    "beef": "cooked_beef", "porkchop": "cooked_porkchop", "chicken": "cooked_chicken",
    "mutton": "cooked_mutton", "rabbit": "cooked_rabbit", "cod": "cooked_cod",
    "salmon": "cooked_salmon", "potato": "baked_potato",
}
_COOKED = {k: v for k, v in _SMELT.items() if v.startswith("cooked_")}
_LOGS = {"*_log", "*_wood", "*_stem", "*_hyphae"}

_GATHER = re.compile(r"^(?:mine|collect|gather|obtain|chop|get)\s+(\d+)\s+(.+)$", re.IGNORECASE)
_CRAFT = re.compile(r"^craft\s+(\d+)\s+(.+)$", re.IGNORECASE)
_SMELT_TASK = re.compile(r"^(?:smelt|cook)\s+(\d+)\s+(.+)$", re.IGNORECASE)
_DIG_DOWN = re.compile(r"^dig\s+down\b", re.IGNORECASE)
# words after the item that do not name it: "Mine 5 iron_ore with stone_pickaxe"
_TAIL = re.compile(r"\s+(?:with|using|from|by|in|at|near)\b.*$", re.IGNORECASE)
# a second step or a purpose: the named item may be used up by the end ("... to craft planks")
_COMPOUND = re.compile(r"\b(?:and|then|to|for|into|so)\b|[,;]", re.IGNORECASE)
_BLOCKS = re.compile(r"\s+blocks?$", re.IGNORECASE)


def _load_drops() -> Dict[str, List[str]]:
    """block name -> names of the items it drops (empty list: nothing fixed)."""
    for root in [p for p in _NODE_MODULES if p]:
        data = os.path.join(root, "minecraft-data", "minecraft-data", "data", "pc", "1.19")
        try:
            with open(os.path.join(data, "items.json"), encoding="utf-8") as f:
                name = {i["id"]: i["name"] for i in json.load(f)}
            with open(os.path.join(data, "blocks.json"), encoding="utf-8") as f:
                blocks = json.load(f)
        except (OSError, ValueError):
            continue
        return {
            b["name"]: [name[d] for d in b.get("drops", []) if isinstance(d, int) and d in name]
            for b in blocks
        }
    return {}


class TaskCheck:
    def __init__(self, checker: Optional[LessonChecker] = None, drops: Optional[Dict[str, List[str]]] = None):
        self.checker = checker or LessonChecker()
        self.drops = _load_drops() if drops is None else drops

    @property
    def ready(self) -> bool:
        return bool(self.checker.items and self.drops)

    def _exact(self, phrase: str) -> Set[str]:
        """Every item or block the whole phrase can name, singular and plural: 'bricks' -> {bricks, brick}."""
        flat = "_".join(phrase.lower().replace("_", " ").split())
        if not flat:
            return set()
        cands = {flat, flat + "s", flat[:-1] if flat.endswith("s") else "",
                 flat[:-2] if flat.endswith("es") else "", flat[:-3] + "y" if flat.endswith("ies") else ""}
        known = self.checker.items | set(self.drops)
        return {c for c in cands if c and c in known}

    def _names(self, phrase: str, kind: str) -> Set[str]:
        """The items the phrase names, or an empty set when it is not clearly one item.

        A trailing "with ..." may be part of the name ("minecart with chest" is chest_minecart),
        so after cutting it the head also matches any item containing it ("~minecart").
        "X blocks" is read as X only when mining ("stone blocks"); "Craft 1 lapis lazuli block"
        is the storage block, which is not named that way, so no verdict.
        """
        phrase = phrase.strip().rstrip(".!?,;: ")
        names = self._exact(phrase)  # "flint and steel", "grass block"
        if names:
            return names
        if _COMPOUND.search(phrase):  # "oak_log and craft 4 oak_planks", "raw_iron to make a pickaxe"
            return set()
        head = _TAIL.sub("", phrase)
        cut = head != phrase
        names = self._exact(head)  # "coal block from coal"
        if not names and kind == "gather":
            names = self._exact(_BLOCKS.sub("", head))  # "stone blocks"
        if names and cut:
            names = names | {"~" + n for n in names}
        return names

    def _wanted(self, phrase: str, kind: str) -> Optional[Set[str]]:
        """Item names, '*_suffix' families or '~part' substrings whose gain shows the task
        happened; None: cannot tell."""
        flat = "_".join(_BLOCKS.sub("", phrase.strip().rstrip(".!?,;: ")).lower().replace("_", " ").split())
        if flat in ("log", "logs", "wood", "wood_log", "wood_logs", "tree", "trees"):
            return set(_LOGS) if kind == "gather" else None
        if flat in ("plank", "planks", "wood_plank", "wood_planks", "wooden_planks"):
            return {"*_planks"} if kind in ("gather", "craft") else None
        names = self._names(phrase, kind)
        if kind != "gather":  # crafted and smelted things are items; drop block-only names (wall_torch)
            names = {n for n in names if n.startswith("~") or n in self.checker.items}
        if not names:
            return None
        if kind == "craft":
            return names
        if kind == "smelt":
            if any(n in _SMELT and n in _SMELT.values() for n in names):
                return None  # "Smelt 3 stone": cobblestone -> stone, or stone -> smooth stone?
            products = {_SMELT[n] for n in names if n in _SMELT}
            products |= {n for n in names if n in _SMELT.values()}
            return products or None
        wanted = set(names)
        for n in names:
            if n.startswith("~"):
                continue
            if n.endswith("_ore"):  # the other ore variant (Silk Touch keeps the block)
                other = n[len("deepslate_"):] if n.startswith("deepslate_") else "deepslate_" + n
                wanted |= {other} | set(self.drops.get(other, []))
            if n in _COOKED:  # an animal killed by fire or lava drops cooked meat
                wanted.add(_COOKED[n])
            if n.endswith("_log") or n.endswith("_wood"):
                stem = n[: n.rfind("_")]
                wanted |= {stem + "_log", stem + "_wood"}
            if n in self.drops:
                if not self.drops[n] and n not in _EXTRA_DROPS:
                    return None  # leaves, ice, glass: nothing fixed to look for
                wanted |= set(self.drops[n])
            wanted |= _EXTRA_DROPS.get(n, set())
        return wanted

    @staticmethod
    def _gained(wanted: Set[str], before: Dict[str, int], after: Dict[str, int]) -> int:
        total = 0
        for name in set(after):
            if name in wanted or any(
                (w.startswith("*") and name.endswith(w[1:])) or (w.startswith("~") and w[1:] in name)
                for w in wanted
            ):
                total += max(0, after.get(name, 0) - before.get(name, 0))
        return total

    def check(self, task: str, baseline: dict, position: dict, inventory: dict,
              attempt_start: Optional[dict] = None) -> Optional[str]:
        """A reason the task did not happen, or None when the game does not contradict success.

        baseline: {"position", "inventory"} when the task started; attempt_start: the same
        when this attempt started (None on the first attempt).
        """
        if not self.ready or baseline is None:
            return None
        starts = [baseline] + ([attempt_start] if attempt_start else [])
        try:
            task = task.strip()
            if _DIG_DOWN.match(task):
                if _COMPOUND.search(task[len("dig down"):].replace(" to y", " y")):
                    return None  # "Dig down ... and come back up": the end height says nothing
                y = float(position["y"])
                if all(y > float(s["position"]["y"]) - 1 for s in starts):
                    return (f"Game check: the bot did not move down during this task "
                            f"(y={float(baseline['position']['y']):.0f} at the start, y={y:.0f} now).")
                return None
            for pattern, kind in ((_GATHER, "gather"), (_CRAFT, "craft"), (_SMELT_TASK, "smelt")):
                m = pattern.match(task)
                if not m:
                    continue
                if int(m.group(1)) <= 0:
                    return None
                wanted = self._wanted(m.group(2), kind)
                if not wanted:
                    return None
                after = inventory or {}
                if all(self._gained(wanted, s.get("inventory") or {}, after) <= 0 for s in starts):
                    names = ", ".join(sorted(w.replace("*_", "any ") for w in wanted))
                    return (f"Game check: no {names} was gained during this task "
                            f"(items already in the inventory before the task do not count).")
                return None
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return None
