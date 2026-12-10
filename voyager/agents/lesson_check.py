"""Check lessons against the game's own data before lesson memory keeps them.

A small model writing lessons from its mistakes also writes wrong "facts":
in the qwen3.5 run it claimed bot.dig does not exist in Mineflayer, and that
2 sticks take 6 oak_planks (the recipe is 2 planks -> 4 sticks). A wrong lesson
is shown again in later prompts, so lessons are checked against:

- the Minecraft 1.19 recipes and item names from minecraft-data, and
- the members of Mineflayer's Bot interface (its index.d.ts) plus the plugins
  Voyager loads,

both shipped in the image under voyager/env/mineflayer/node_modules. Explanations
("since ...", "because ...") are cut off first: the action is what the bot needs,
and the stated reason is where most wrong claims were. When the data cannot be
found the checks are skipped (and say so), they never stop a run.
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, List, Optional, Set, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_NODE_MODULES = [
    os.environ.get("VOYAGER_NODE_MODULES", ""),
    os.path.join(_HERE, "..", "env", "mineflayer", "node_modules"),
    "/app/voyager/env/mineflayer/node_modules",  # the image, e.g. when tests mount the repo elsewhere
]
# Members added by the plugins Voyager loads (voyager/env/mineflayer/index.js), by Voyager itself,
# and the event emitter methods Bot inherits.
_EXTRA_BOT_MEMBERS = {
    "pathfinder", "collectBlock", "pvp", "tool", "hawkEye",
    "waitTicks", "globalTickCounter", "stuckTickCounter", "stuckPosList", "cumulativeObs",
    "on", "once", "off", "emit", "addListener", "removeListener", "removeAllListeners",
    "listeners", "listenerCount", "prependListener", "prependOnceListener",
}
_EXPLANATION = re.compile(r"[,;:]?\s+(?:since|because)\b.*$", re.IGNORECASE | re.DOTALL)
_BOT_MEMBER = re.compile(r"\bbot\.([A-Za-z_]\w*)", re.IGNORECASE)
# "bot.dig doesn't exist", "bot.dig() is not a function", "bot.dig is undefined": the denial must follow bot.X
_DENIAL = re.compile(
    r"\bbot\.([A-Za-z_]\w*)(?:\(\))?\s+(?:function\s+|method\s+)?"
    r"(?:(?:does\s*n[o']?t|does\s+not|is\s*n[o']?t|is\s+not)\s+(?:exist|a\s+function|a\s+method|available|defined)"
    r"|is\s+(?:undefined|unavailable|missing))",
    re.IGNORECASE,
)
# "never use bot.dig because it does not exist": the denial refers back to bot.X as "it"
_DENIAL_IT = re.compile(
    r"\bbot\.([A-Za-z_]\w*)(?:\(\))?[^.;]{0,40}?\b(?:because|since|as)\s+it\s+"
    r"(?:(?:does\s*n[o']?t|does\s+not|is\s*n[o']?t|is\s+not)\s+(?:exist|a\s+function|a\s+method|available|defined)"
    r"|is\s+(?:undefined|unavailable|missing))",
    re.IGNORECASE,
)
_NUMBER =r"(?<![\d.\-/])(\d+)(?![\d.])"
_ITEM = r"([a-z][a-z_]*(?:\s+[a-z][a-z_]*){0,2})"
_COUNTED = re.compile(_NUMBER + r"\s+" + _ITEM, re.IGNORECASE)
_CONNECT = r"(?:using|from|with|needs?|requires?|takes?|costs?)"
# "craft 2 sticks (first) using 6 oak_planks": output, then what it is made from
_OUT_FIRST = re.compile(r"\b(?:craft|crafts|crafting|make|makes|making)\s+" + _NUMBER + r"\s+(.+?)\s+"
                        + _CONNECT + r"\s+(.+)$", re.IGNORECASE)
# "use 6 oak_planks to craft 2 sticks"
_IN_FIRST = re.compile(r"\b(?:use|using)\s+(.+?)\s+to\s+(?:craft|make)\s+" + _NUMBER + r"\s+" + _ITEM,
                       re.IGNORECASE)
_CLAUSE_END = re.compile(r"[.;!?]\s|,\s*then\b|\bthen\b|\bbefore\b|\bafter\b|\bif\b|\bwhen\b|\bunless\b",
                         re.IGNORECASE)


class LessonChecker:
    def __init__(self, node_modules: Optional[str] = None):
        self.items: Set[str] = set()
        # result item -> [(result count, {ingredient: count per craft})]
        self.recipes: Dict[str, List[Tuple[int, Dict[str, int]]]] = {}
        self.bot_members: Set[str] = set()
        self.missing: List[str] = []
        roots = [node_modules] if node_modules else [p for p in _NODE_MODULES if p]
        root = next((r for r in roots if os.path.isdir(os.path.join(r, "minecraft-data"))), None)
        if root is None:
            self.missing.append("node_modules with minecraft-data and mineflayer")
            return
        self._load_recipes(os.path.join(root, "minecraft-data", "minecraft-data", "data", "pc", "1.19"))
        self._load_bot(os.path.join(root, "mineflayer", "index.d.ts"))

    # ----------------------------------------------------------------- loading

    def _load_recipes(self, data_dir: str):
        try:
            with open(os.path.join(data_dir, "items.json"), encoding="utf-8") as f:
                items = json.load(f)
            with open(os.path.join(data_dir, "recipes.json"), encoding="utf-8") as f:
                recipes = json.load(f)
        except (OSError, ValueError):
            self.missing.append("minecraft-data 1.19 items/recipes")
            return
        name = {i["id"]: i["name"] for i in items}
        self.items = set(name.values())
        for result_id, variants in recipes.items():
            out = name.get(int(result_id))
            for r in variants:
                cells = [c for row in r.get("inShape", []) for c in row] + list(r.get("ingredients", []))
                if not out or any(not isinstance(c, (int, type(None))) for c in cells):
                    continue  # an ingredient format we do not read: skip rather than guess
                need: Dict[str, int] = {}
                for c in cells:
                    if c is not None and c in name:
                        need[name[c]] = need.get(name[c], 0) + 1
                self.recipes.setdefault(out, []).append((r["result"]["count"], need))

    def _load_bot(self, dts: str):
        try:
            with open(dts, encoding="utf-8") as f:
                text = f.read()
        except OSError:
            self.missing.append("mineflayer index.d.ts")
            return
        m = re.search(r"export interface Bot\b[^{]*\{(.*?)\n\}", text, re.DOTALL)
        if not m:
            self.missing.append("Bot interface in mineflayer index.d.ts")
            return
        self.bot_members = set(re.findall(r"^\s{2}(\w+)\??\s*[:(<]", m.group(1), re.MULTILINE))
        self.bot_members |= _EXTRA_BOT_MEMBERS

    # ------------------------------------------------------------------ checks

    @staticmethod
    def strip_explanation(lesson: str) -> str:
        """'When X, do Y since Z' -> 'When X, do Y.' Kept whole if too little would remain."""
        cut = _EXPLANATION.sub("", lesson).rstrip(" ,;:.")
        if cut == lesson.rstrip(" ,;:.") or len(cut.split()) < 4:
            return lesson
        return cut + "."

    def _item(self, phrase: str) -> Optional[str]:
        """'oak planks' / 'sticks' / 'iron_ingots' / 'oak plank' -> an item name, or None.

        Tries the longest prefix first, so '2 sticks first' finds stick and '1 oak fence gate' oak_fence_gate.
        """
        words = phrase.lower().replace("_", " ").split()
        for n in range(len(words), 0, -1):
            cand = "_".join(words[:n])
            for c in (cand, cand + "s", cand[:-1] if cand.endswith("s") else "",
                      cand[:-2] if cand.endswith("es") else "", cand[:-3] + "y" if cand.endswith("ies") else ""):
                if c and c in self.items:
                    return c
        return None

    def _counted(self, text: str) -> List[Tuple[int, str]]:
        out = []
        for count, phrase in _COUNTED.findall(text):
            item = self._item(phrase)
            if item and int(count) > 0:
                out.append((int(count), item))
        return out

    def _recipe_claims(self, lesson: str) -> List[Tuple[int, str, int, str]]:
        """(n_out, out, n_in, ingredient) stated as one craft, in a clear sentence pattern only."""
        claims = []
        for clause in _CLAUSE_END.split(lesson):
            m = _OUT_FIRST.search(clause)
            if m:
                out = self._item(m.group(2))
                if out:
                    claims += [(int(m.group(1)), out, n, ing) for n, ing in self._counted(m.group(3))]
                continue
            m = _IN_FIRST.search(clause)
            if m:
                out = self._item(m.group(3))
                if out:
                    claims += [(int(m.group(2)), out, n, ing) for n, ing in self._counted(m.group(1))]
        return claims

    def check(self, lesson: str) -> Optional[str]:
        """A reason to reject the lesson, or None if nothing in it contradicts the game's data.

        Run it on the lesson as written (with its explanation): a lesson justified by a false
        API claim is rejected even though the claim would be cut off.
        """
        if self.bot_members:
            members = _BOT_MEMBER.findall(lesson)
            unknown = sorted({m for m in members if m not in self.bot_members})
            if unknown:
                return f"unknown Mineflayer API: {', '.join('bot.' + m for m in unknown)}"
            denied = sorted({m for m in _DENIAL.findall(lesson) + _DENIAL_IT.findall(lesson)
                             if m in self.bot_members})
            if denied:
                return f"claims an existing Mineflayer API is missing: {', '.join('bot.' + m for m in denied)}"
        if self.recipes:
            for n_out, out, n_in, ing in self._recipe_claims(lesson):
                options = [math.ceil(n_out / made) * need[ing]
                           for made, need in self.recipes.get(out, []) if ing in need]
                if options and n_in not in options:
                    return (f"recipe: {n_out} {out} take {' or '.join(map(str, sorted(set(options))))} "
                            f"{ing}, not {n_in}")
        return None
