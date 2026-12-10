from voyager.prompts import load_prompt
from voyager.utils.json_utils import fix_and_parse_json
from voyager.llm import ChatModel, HumanMessage, SystemMessage


class CriticAgent:
    def __init__(
        self,
        model_name="gpt-3.5-turbo",
        temperature=0,
        request_timout=120,
        mode="auto",
        delta_rules=False,
    ):
        # delta_rules: tell the critic how to judge with the changes section (render_changes);
        # upstream's rules and examples judge from the final inventory only
        self.delta_rules = delta_rules
        self.llm = ChatModel(
            agent="critic",
            model_name=model_name,
            temperature=temperature,
            request_timeout=request_timout,
        )
        assert mode in ["auto", "manual"]
        self.mode = mode

    _FORMAT_LINE = "You should only respond in JSON format as described below:\n"
    _DELTA_RULES = (
        "Changes since the task started: what the game measured while the task ran (height and "
        "horizontal distance moved, items gained, items used). Whenever this section is present, "
        "even if it says \"none\", it replaces the rules above that judge from the final inventory:\n"
        "- A task to mine, collect, chop, craft, smelt or cook items succeeds only if \"Items gained\" "
        "shows at least the requested number (at least 1 if no number is given) of matching items. "
        "A generic name matches every kind (wood logs: any *_log; planks: any *_planks), and mining a "
        "block matches what it drops (stone gives cobblestone, an ore gives its raw metal, coal, "
        "diamond, redstone or lapis lazuli). Items that were in the inventory before the task never "
        "count, however many there are.\n"
        "- A task to kill mobs succeeds if drops of that mob are in \"Items gained\" (one mob can drop "
        "several items or none, so do not require an exact count).\n"
        "- A task to go to or dig down to a height succeeds only if the final y is at that height (for "
        "digging down, at or below it); a task to dig down a number of blocks needs a height change "
        "of that many. A task to explore for or find something succeeds only if it is now in Nearby "
        "blocks.\n"
        "- A task to equip an item is judged by Equipment, and a task to eat by Hunger.\n\n"
    )
    # upstream's input notes and examples judge from the final inventory; with the rules above
    # they are rewritten to show the changes section, plus one failure the runs hit
    _CHANGES_EXAMPLE = (
        "Changes since the task started (measured by the game, not taken from the chat log):\n"
        "Position: y 70.0 -> 70.0 (same height), {moved} blocks horizontally\n"
        "Items gained: {gained}\n"
        "Items used or lost: none\n\n"
    )
    _EXAMPLE_EDITS = (
        ("For mining and smelting tasks, you only need to check inventory.",
         "For mining and smelting tasks, check \"Items gained\" in the changes since the task started."),
        ("Inventory (2/36): {'oak_log':2, 'spruce_log':2}\n\n",
         "Inventory (2/36): {'oak_log':2, 'spruce_log':2}\n\n"
         + _CHANGES_EXAMPLE.format(moved=6, gained="oak_log +2, spruce_log +2")),
        ("You need to mine 3 wood logs. You have 2 oak logs and 2 spruce logs, which add up to 4 wood logs.",
         "You need to mine 3 wood logs. During the task you gained 2 oak logs and 2 spruce logs, 4 wood logs in all."),
        ("Inventory (2/36): {'raw_iron': 5, 'stone_pickaxe': 1}\n\n",
         "Inventory (2/36): {'raw_iron': 5, 'stone_pickaxe': 1}\n\n"
         + _CHANGES_EXAMPLE.format(moved=9, gained="raw_iron +5")),
        ("Mining iron_ore in Minecraft will get raw_iron. You have 5 raw_iron in your inventory.",
         "Mining iron_ore in Minecraft will get raw_iron. You gained 5 raw_iron during the task."),
        ("INPUT:\nBiome: plains\n",
         "INPUT:\nInventory (4/36): {'cobblestone': 90, 'stick': 4, 'crafting_table': 1, 'stone_pickaxe': 1}\n\n"
         + _CHANGES_EXAMPLE.format(moved=0, gained="none")
         + "Task: Mine 10 cobblestone\n\nRESPONSE:\n{\n"
         "    \"reasoning\": \"You have 90 cobblestone, but they were in the inventory before the task: "
         "Items gained is none, so nothing was mined.\",\n"
         "    \"success\": false,\n"
         "    \"critique\": \"Mine 10 more stone blocks; the cobblestone you already had does not count.\"\n"
         "}\n\nINPUT:\nBiome: plains\n"),
        ("Inventory (11/36): {... ,'rotten_flesh': 1}\n\n",
         "Inventory (11/36): {... ,'rotten_flesh': 1}\n\n"
         + _CHANGES_EXAMPLE.format(moved=5, gained="rotten_flesh +1")),
        ("You have rotten flesh in your inventory, which means you successfully killed one zombie.",
         "You gained rotten flesh during the task, which means you successfully killed one zombie."),
    )

    def render_system_message(self):
        content = load_prompt("critic")
        if self.delta_rules:
            assert self._FORMAT_LINE in content
            for old, new in self._EXAMPLE_EDITS:
                assert content.count(old) == 1, old
                content = content.replace(old, new)
            content = content.replace(self._FORMAT_LINE, self._DELTA_RULES + self._FORMAT_LINE)
        system_message = SystemMessage(content=content)
        return system_message

    @staticmethod
    def render_changes(baseline, position, inventory):
        """What changed since the task started, from the game's observations (VOYAGER_CRITIC_DELTA).

        The critic otherwise sees only the state after the attempt, so it cannot tell
        whether the bot moved down or how many items this task added, and it can be
        talked into success by what the code printed in chat.
        """
        start = baseline["position"]
        dy = position["y"] - start["y"]
        if dy <= -1:
            vertical = f"moved down {-dy:.0f} blocks"
        elif dy >= 1:
            vertical = f"moved up {dy:.0f} blocks"
        else:
            vertical = "same height"
        horizontal = ((position["x"] - start["x"]) ** 2 + (position["z"] - start["z"]) ** 2) ** 0.5
        before, after = baseline["inventory"] or {}, inventory or {}
        change = {k: after.get(k, 0) - before.get(k, 0) for k in sorted(set(before) | set(after))}
        gained = [f"{k} +{v}" for k, v in change.items() if v > 0]
        lost = [f"{k} {v}" for k, v in change.items() if v < 0]
        return (
            "Changes since the task started (measured by the game, not taken from the chat log):\n"
            f"Position: y {start['y']:.1f} -> {position['y']:.1f} ({vertical}), "
            f"{horizontal:.0f} blocks horizontally\n"
            f"Items gained: {', '.join(gained) if gained else 'none'}\n"
            f"Items used or lost: {', '.join(lost) if lost else 'none'}\n\n"
        )

    def render_human_message(self, *, events, task, context, chest_observation, baseline=None):
        assert events[-1][0] == "observe", "Last event must be observe"
        biome = events[-1][1]["status"]["biome"]
        time_of_day = events[-1][1]["status"]["timeOfDay"]
        voxels = events[-1][1]["voxels"]
        health = events[-1][1]["status"]["health"]
        hunger = events[-1][1]["status"]["food"]
        position = events[-1][1]["status"]["position"]
        equipment = events[-1][1]["status"]["equipment"]
        inventory_used = events[-1][1]["status"]["inventoryUsed"]
        inventory = events[-1][1]["inventory"]

        for i, (event_type, event) in enumerate(events):
            if event_type == "onError":
                print(f"\033[31mCritic Agent: Error occurs {event['onError']}\033[0m")
                return None

        observation = ""

        observation += f"Biome: {biome}\n\n"

        observation += f"Time: {time_of_day}\n\n"

        if voxels:
            observation += f"Nearby blocks: {', '.join(voxels)}\n\n"
        else:
            observation += f"Nearby blocks: None\n\n"

        observation += f"Health: {health:.1f}/20\n\n"
        observation += f"Hunger: {hunger:.1f}/20\n\n"

        observation += f"Position: x={position['x']:.1f}, y={position['y']:.1f}, z={position['z']:.1f}\n\n"

        observation += f"Equipment: {equipment}\n\n"

        if inventory:
            observation += f"Inventory ({inventory_used}/36): {inventory}\n\n"
        else:
            observation += f"Inventory ({inventory_used}/36): Empty\n\n"

        observation += chest_observation

        if baseline is not None:
            observation += self.render_changes(baseline, position, inventory)

        observation += f"Task: {task}\n\n"

        if context:
            observation += f"Context: {context}\n\n"
        else:
            observation += f"Context: None\n\n"

        print(f"\033[31m****Critic Agent human message****\n{observation}\033[0m")
        return HumanMessage(content=observation)

    def human_check_task_success(self):
        confirmed = False
        success = False
        critique = ""
        while not confirmed:
            success = input("Success? (y/n)")
            success = success.lower() == "y"
            critique = input("Enter your critique:")
            print(f"Success: {success}\nCritique: {critique}")
            confirmed = input("Confirm? (y/n)") in ["y", ""]
        return success, critique

    def ai_check_task_success(self, messages, max_retries=5):
        if max_retries == 0:
            print(
                "\033[31mFailed to parse Critic Agent response. Consider updating your prompt.\033[0m"
            )
            return False, ""

        if messages[1] is None:
            return False, ""

        critic = self.llm(messages).content
        print(f"\033[31m****Critic Agent ai message****\n{critic}\033[0m")
        try:
            response = fix_and_parse_json(critic)
            assert response["success"] in [True, False]
            if "critique" not in response:
                response["critique"] = ""
            return response["success"], response["critique"]
        except Exception as e:
            print(f"\033[31mError parsing critic response: {e} Trying again!\033[0m")
            return self.ai_check_task_success(
                messages=messages,
                max_retries=max_retries - 1,
            )

    def check_task_success(
        self, *, events, task, context, chest_observation, max_retries=5, baseline=None
    ):
        human_message = self.render_human_message(
            events=events,
            task=task,
            context=context,
            chest_observation=chest_observation,
            baseline=baseline,
        )

        messages = [
            self.render_system_message(),
            human_message,
        ]

        if self.mode == "manual":
            return self.human_check_task_success()
        elif self.mode == "auto":
            return self.ai_check_task_success(
                messages=messages, max_retries=max_retries
            )
        else:
            raise ValueError(f"Invalid critic agent mode: {self.mode}")
