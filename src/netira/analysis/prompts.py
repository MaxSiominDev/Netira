from hashlib import sha256
from importlib.resources import files

from netira.ai.agent import effective_instructions

_TASKS = ("selection", "classification", "profile")


def load_prompt(task: str) -> str:
    if task not in _TASKS:
        raise ValueError(f"Unknown analysis task: {task}")
    return (files("netira.analysis") / "prompts" / f"{task}.md").read_text(
        encoding="utf-8"
    )


def prompt_hashes() -> dict[str, str]:
    return {
        task: sha256(effective_instructions(load_prompt(task)).encode()).hexdigest()
        for task in _TASKS
    }
