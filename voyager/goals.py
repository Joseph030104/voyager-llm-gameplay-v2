"""Minecraft advancements as an objective score and, optionally, as the curriculum's goal.

The server stores each player's advancements in
<world>/advancements/<uuid>.json, with a timestamp per criterion. That record
comes from the game itself, so unlike the critic agent it cannot be fooled by
the bot claiming success in chat.

- ``read_advancements`` reads the file for any world, so every run (and old
  worlds) can be scored after the fact without changing the bot's behaviour.
- Goal mode (VOYAGER_GOAL=1) also reads it during the run and gives the
  curriculum the next advancement of GOALS to work toward.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Story-tab advancements in the order the curriculum is asked to unlock them
# (id, in-game title, what the game requires). The first six are the tech tree.
GOALS: List[Tuple[str, str, str]] = [
    ("minecraft:story/root", "Minecraft", "have a crafting_table in your inventory"),
    ("minecraft:story/mine_stone", "Stone Age", "mine stone with a wooden_pickaxe to get cobblestone"),
    ("minecraft:story/upgrade_tools", "Getting an Upgrade", "craft a stone_pickaxe"),
    ("minecraft:story/smelt_iron", "Acquire Hardware",
     "mine iron_ore with a stone_pickaxe and smelt the raw_iron into an iron_ingot in a furnace"),
    ("minecraft:story/iron_tools", "Isn't It Iron Pick", "craft an iron_pickaxe"),
    ("minecraft:story/mine_diamond", "Diamonds!",
     "mine diamond_ore with an iron_pickaxe to get a diamond (diamond_ore is deep underground, below y=16)"),
    ("minecraft:story/obtain_armor", "Suit Up", "craft and have any piece of iron armor, e.g. iron_chestplate"),
    ("minecraft:story/lava_bucket", "Hot Stuff", "fill a bucket with lava to get a lava_bucket"),
    ("minecraft:story/form_obsidian", "Ice Bucket Challenge",
     "obtain obsidian (water poured on a lava source makes obsidian; mine it with a diamond_pickaxe)"),
    ("minecraft:story/shiny_gear", "Cover Me with Diamonds", "craft and have any piece of diamond armor"),
    ("minecraft:story/enchant_item", "Enchanter", "enchant an item at an enchanting_table"),
    ("minecraft:story/enter_the_nether", "We Need to Go Deeper", "build, light and enter a nether portal"),
]
TECH_TREE = [g[0] for g in GOALS[:6]]


def offline_uuid(name: str) -> str:
    """Java's UUID.nameUUIDFromBytes("OfflinePlayer:" + name), the id offline-mode servers use."""
    digest = bytearray(hashlib.md5(f"OfflinePlayer:{name}".encode("utf-8")).digest())
    digest[6] = (digest[6] & 0x0F) | 0x30  # version 3
    digest[8] = (digest[8] & 0x3F) | 0x80  # IETF variant
    return str(uuid.UUID(bytes=bytes(digest)))


def advancements_path(world_dir: str, player: str = "bot") -> str:
    return os.path.join(world_dir, "advancements", f"{offline_uuid(player)}.json")


def read_advancements(world_dir: str, player: str = "bot", attempts: int = 4) -> Optional[Dict[str, str]]:
    """Completed non-recipe advancements -> time of their last criterion (ISO 8601).

    {} if the file does not exist yet. None if it could not be parsed after a few
    attempts (the server may be rewriting it), so callers can keep what they knew.
    """
    path = advancements_path(world_dir, player)
    data = None
    for i in range(attempts):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            break
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            time.sleep(0.5)
    if not isinstance(data, dict):
        return None
    done = {}
    for key, value in data.items():
        if not isinstance(value, dict) or not value.get("done") or ":recipes/" in key:
            continue
        times = [
            datetime.strptime(t, "%Y-%m-%d %H:%M:%S %z")
            for t in value.get("criteria", {}).values()
        ]
        done[key] = max(times).isoformat() if times else ""
    return done


def next_goal(done: Dict[str, str]) -> Optional[Tuple[str, str, str]]:
    for goal in GOALS:
        if goal[0] not in done:
            return goal
    return None


def render_goal(done: Dict[str, str]) -> str:
    """The text the curriculum agent sees in goal mode."""
    unlocked = [title for gid, title, _ in GOALS if gid in done]
    goal = next_goal(done)
    if goal is None:
        text = "Goal: all goal advancements are unlocked. Explore and discover new things.\n\n"
    else:
        text = f'Goal: unlock the advancement "{goal[1]}": {goal[2]}.\n\n'
    text += f"Advancements unlocked so far: {', '.join(unlocked) if unlocked else 'None'}\n\n"
    return text
