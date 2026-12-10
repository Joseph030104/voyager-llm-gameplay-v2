"""Lesson memory: remember mistakes across tasks (optional, off by default).

Upstream Voyager shows the action agent the errors of the current task only.
When a task ends, the reason it failed is lost: the curriculum keeps just the
task name. With lesson memory on, after a task that failed or needed retries
the model writes at most two short lessons from the real execution errors,
chat messages and critiques of that task. Lessons are embedded, and the most
relevant ones are shown to the action agent in later tasks.

Weak models can write wrong lessons, and a wrong lesson would be repeated in
every later prompt. So:
- a lesson is kept only if its quoted evidence appears in the task's feedback;
- its explanation ("since ...") is cut off, and it is checked against the game's
  recipes and Mineflayer's API (voyager/agents/lesson_check.py);
- near-duplicates of an existing lesson are skipped;
- every lesson counts how often it was shown and how often that task then
  succeeded; one shown RETIRE_AFTER times without a success is no longer shown;
- at most MAX_LESSONS are kept, the worst-performing are dropped first.

Everything is written to ckpt/lesson/ (lessons.json, events.jsonl) for analysis.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import voyager.utils as U
from voyager.agents.lesson_check import LessonChecker
from voyager.llm import ChatModel, HumanMessage, SystemMessage, VectorStore
from voyager.prompts import load_prompt

# Line-based so a lesson can never swallow the next "Lesson N:" header. Tolerates **bold** labels.
_LESSON_LINE = re.compile(r"^[*_\s]*Lesson\s*\d*[*_\s]*:[*_\s]*(.*)$", re.IGNORECASE)
_EVIDENCE_LINE = re.compile(r"^[*_\s]*Evidence\s*\d*[*_\s]*:[*_\s]*(.*)$", re.IGNORECASE)
# Also strips an unclosed <think> block (reply cut off while reasoning).
_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _clean_evidence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        return ""
    return text.strip("`\"' ")


class LessonMemory:
    RETIRE_AFTER = 5
    MAX_LESSONS = 50
    # chromadb returns squared L2; for unit vectors that is 2 - 2cos, so 0.15 ~ cos 0.925
    DUPLICATE_DISTANCE = 0.15
    MIN_EVIDENCE_CHARS = 8
    MIN_LESSON_CHARS = 15
    MAX_LESSON_CHARS = 300
    MAX_CODE_CHARS = 1500

    def __init__(
        self,
        model_name: str,
        temperature: float = 0,
        request_timout: float = 120,
        ckpt_dir: str = "ckpt",
        resume: bool = False,
        retrieval_top_k: int = 3,
        embedding_function=None,
        checker: Optional[LessonChecker] = None,
    ):
        self.checker = checker or LessonChecker()
        if self.checker.missing:
            print(f"\033[41mLesson Memory: fact checks partly off, not found: {self.checker.missing}\033[0m")
        self.llm = ChatModel(
            agent="lesson",
            model_name=model_name,
            temperature=temperature,
            request_timeout=request_timout,
        )
        self.retrieval_top_k = retrieval_top_k
        self.dir = f"{ckpt_dir}/lesson"
        U.f_mkdir(f"{self.dir}/vectordb")
        self.path = f"{self.dir}/lessons.json"
        self.events_path = f"{self.dir}/events.jsonl"
        if resume and os.path.exists(self.path):
            print(f"\033[36mLoading Lesson Memory from {self.dir}\033[0m")
            self.lessons: Dict[str, Dict[str, Any]] = U.load_json(self.path)
        else:
            self.lessons = {}
        self.vectordb = VectorStore(
            collection_name="lesson_vectordb",
            persist_directory=f"{self.dir}/vectordb",
            embedding_function=embedding_function,
        )
        if self.vectordb._collection.count() != len(self.lessons):
            self._rebuild_index()

    # ------------------------------------------------------------------ storage

    def _save(self):
        U.dump_json(self.lessons, self.path)

    def _log_event(self, record: Dict[str, Any]):
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _rebuild_index(self):
        ids = self.vectordb._collection.get()["ids"]
        if ids:
            self.vectordb._collection.delete(ids=ids)
        if self.lessons:
            self.vectordb.add_texts(
                texts=[v["text"] for v in self.lessons.values()],
                ids=list(self.lessons),
                metadatas=[{"id": k} for k in self.lessons],
            )

    def _next_id(self) -> str:
        nums = [int(k[1:]) for k in self.lessons if k[1:].isdigit()]
        return f"L{(max(nums) + 1) if nums else 1:03d}"

    def _evict_if_full(self):
        while len(self.lessons) > self.MAX_LESSONS:
            def badness(item):
                _, v = item
                rate = v["succeeded"] / v["shown"] if v["shown"] else 1.0
                return (not v["retired"], rate, -v["shown"], v["created_iteration"])

            victim, _ = min(self.lessons.items(), key=badness)
            self.vectordb._collection.delete(ids=[victim])
            self.lessons.pop(victim)

    # ---------------------------------------------------------------- retrieval

    def retrieve(self, query: str) -> List[str]:
        """Ids of the most relevant lessons that are not retired."""
        count = self.vectordb._collection.count()
        if count == 0 or not any(not v["retired"] for v in self.lessons.values()):
            return []
        docs = self.vectordb.similarity_search_with_score(
            query, k=min(count, self.retrieval_top_k * 3)
        )
        ids = []
        for doc, _ in docs:
            lid = doc.metadata.get("id")
            if lid in self.lessons and not self.lessons[lid]["retired"]:
                ids.append(lid)
        return ids[: self.retrieval_top_k]

    def render(self, ids: List[str]) -> str:
        if not ids:
            return ""
        lines = "\n".join(f"- {self.lessons[i]['text']}" for i in ids if i in self.lessons)
        return f"Lessons from your earlier mistakes:\n{lines}\n\n"

    def record_outcome(self, ids: List[str], success: bool, task: str = "", iteration: int = -1):
        if not ids:
            return
        for lid in ids:
            v = self.lessons.get(lid)
            if v is None:
                continue
            v["shown"] += 1
            if success:
                v["succeeded"] += 1
            if v["shown"] >= self.RETIRE_AFTER and v["succeeded"] == 0:
                v["retired"] = True
        self._save()
        self._log_event({"type": "outcome", "iteration": iteration, "task": task,
                         "success": success, "shown": ids})

    # --------------------------------------------------------------- reflection

    @staticmethod
    def feedback_text(attempts: List[Dict[str, Any]]) -> str:
        """Only the feedback the bot received (no code): evidence must come from here."""
        parts = []
        for a in attempts:
            parts += a.get("errors", []) + a.get("chat", [])
            if a.get("critique"):
                parts.append(a["critique"])
            if a.get("terminated"):
                parts.append(a["terminated"])
        return "\n".join(p for p in parts if p)

    def _render_attempts(self, task: str, attempts: List[Dict[str, Any]], success: bool) -> str:
        out = [f"Task: {task}", f"Final result: {'SUCCESS' if success else 'FAILED'}", ""]
        for n, a in enumerate(attempts, 1):
            out.append(f"Attempt {n}:")
            if a.get("code"):
                code = a["code"]
                if len(code) > self.MAX_CODE_CHARS:
                    code = code[: self.MAX_CODE_CHARS] + "\n// ... (truncated)"
                out.append(f"Program:\n{code}")
            out.append("Execution error: " + ("\n".join(a.get("errors", [])) or "No error"))
            out.append("Chat log: " + ("\n".join(a.get("chat", [])) or "None"))
            if a.get("critique"):
                out.append(f"Critique: {a['critique']}")
            if a.get("terminated"):
                out.append(f"Rollout terminated: {a['terminated']}")
            if a.get("inventory") is not None:
                out.append(f"Inventory after attempt: {a['inventory']}")
            out.append("")
        return "\n".join(out)

    def parse(self, content: str) -> List[Dict[str, str]]:
        """Pairs each "Lesson N:" line with the next "Evidence N:" line. "NONE" yields no pairs."""
        lines = [l.strip() for l in _THINK_RE.sub("", content or "").splitlines()]
        out, lesson, i = [], None, 0
        while i < len(lines):
            m = _LESSON_LINE.match(lines[i])
            if m:
                lesson = " ".join(m.group(1).split()) or None  # a lesson without evidence is dropped
                i += 1
                continue
            m = _EVIDENCE_LINE.match(lines[i])
            if m and lesson:
                evidence = _clean_evidence(m.group(1))
                j = i + 1
                # evidence may sit on the following line(s), e.g. inside a ``` fence
                while not evidence and j < len(lines) and not _LESSON_LINE.match(lines[j]):
                    evidence = _clean_evidence(lines[j])
                    j += 1
                out.append({"lesson": lesson, "evidence": evidence})
                lesson = None
                i = j
                continue
            i += 1
        return out[:2]

    def reflect(self, task: str, attempts: List[Dict[str, Any]], success: bool, iteration: int = -1) -> List[str]:
        """Ask the model for lessons from this task. Returns the ids of lessons added."""
        feedback = self.feedback_text(attempts)
        if not feedback.strip():
            return []
        existing = [self.lessons[i]["text"] for i in self.retrieve(task)]
        human = self._render_attempts(task, attempts, success)
        human += "Existing lessons:\n" + ("\n".join(f"- {t}" for t in existing) or "None")
        reply = self.llm([SystemMessage(content=load_prompt("lesson")), HumanMessage(content=human)])
        candidates = self.parse(reply.content)

        added, rejected = [], []
        haystack = _norm(feedback)
        for c in candidates:
            evidence = c["evidence"]
            lesson = self.checker.strip_explanation(c["lesson"])
            reason = None
            if len(_norm(lesson)) < self.MIN_LESSON_CHARS:
                reason = "too short"
            elif len(lesson) > self.MAX_LESSON_CHARS:
                reason = "too long"
            elif self.checker.check(c["lesson"]):  # as written: a false reason rejects it too
                reason = self.checker.check(c["lesson"])
            elif len(_norm(evidence)) < self.MIN_EVIDENCE_CHARS or _norm(evidence) not in haystack:
                reason = "evidence not found in feedback"
            elif self.vectordb._collection.count():
                (doc, dist), = self.vectordb.similarity_search_with_score(lesson, k=1)
                if dist < self.DUPLICATE_DISTANCE:
                    reason = f"duplicate of {doc.metadata.get('id')}"
            if reason:
                rejected.append({**c, "reason": reason})
                continue
            lid = self._next_id()
            # index first: if this raises, self.lessons is unchanged and stays in sync with it
            self.vectordb.add_texts(texts=[lesson], ids=[lid], metadatas=[{"id": lid}])
            self.lessons[lid] = {
                "text": lesson,
                "written": c["lesson"],  # as the model wrote it, before its explanation was cut
                "evidence": evidence,
                "task": task,
                "created_iteration": iteration,
                "shown": 0,
                "succeeded": 0,
                "retired": False,
            }
            self._save()
            added.append(lid)
        self._evict_if_full()
        self._save()
        added = [i for i in added if i in self.lessons]  # eviction may drop a new one
        self._log_event({"type": "reflect", "iteration": iteration, "task": task, "success": success,
                         "added": {i: self.lessons[i]["text"] for i in added if i in self.lessons},
                         "rejected": rejected})
        if added:
            print(f"\033[36mLesson Memory added: {[self.lessons[i]['text'] for i in added if i in self.lessons]}\033[0m")
        if rejected:
            print(f"\033[36mLesson Memory rejected: {rejected}\033[0m")
        return added
