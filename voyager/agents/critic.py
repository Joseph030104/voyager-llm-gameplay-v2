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
    ):
        self.llm = ChatModel(
            agent="critic",
            model_name=model_name,
            temperature=temperature,
            request_timeout=request_timout,
        )
        assert mode in ["auto", "manual"]
        self.mode = mode

    def render_system_message(self):
        system_message = SystemMessage(content=load_prompt("critic"))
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
