"""
inference.py — Baseline LLM agent inference script for MetaQuestOSEnv.

Runs all 3 tasks sequentially using an OpenAI-compatible LLM client.
Emits structured [START], [STEP], [END] logs as required by the hackathon spec.

Usage:
    python inference.py

Required environment variables:
    API_BASE_URL  — LLM API endpoint
    MODEL_NAME    — Model identifier
    HF_TOKEN      — Hugging Face / API key
"""

from __future__ import annotations
import os
import json
import textwrap
import time
from typing import List, Dict, Any

import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL: str = os.environ.get("API_BASE_URL", "https://api-inference.huggingface.co/v1/")
MODEL_NAME: str = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
API_KEY: str = os.environ.get("HF_TOKEN", "hf_placeholder")

ENV_BASE_URL: str = os.environ.get("ENV_BASE_URL", "http://localhost:7860")

TEMPERATURE: float = 0.2
MAX_TOKENS: int = 256
MAX_STEPS: int = 12
BENCHMARK: str = "MetaQuestOSEnv"

TASK_NAMES: List[str] = [
    "thermal_mitigation",
    "sensor_recovery",
    "kernel_panic_recovery",
]

SYSTEM_PROMPT = """You are an autonomous AI system reliability engineer for a Meta Quest Mixed Reality device.
Your job is to diagnose system failures and issue the correct commands to restore device stability.

RULES:
1. Read the observation carefully — identify what is wrong (temperature, sensor status, kernel state).
2. Issue ONE action per step from the available_actions list ONLY.
3. Output ONLY the action string, nothing else. No explanation, no punctuation.
4. Use QUERY actions to gather information before acting if unsure.
5. Prefer targeted fixes over broad restarts.
6. Actions must match exactly — copy from available_actions.

Example valid output:
EXEC_THERMAL_THROTTLE --enable
"""

# ---------------------------------------------------------------------------
# Logging helpers (MANDATORY FORMAT — do not modify field names or order)
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: str) -> None:
    done_val = str(done).lower()
    error_val = error if error else "none"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Environment HTTP client
# ---------------------------------------------------------------------------

def env_reset(task_id: str, seed: int = 42) -> Dict[str, Any]:
    resp = requests.post(
        f"{ENV_BASE_URL}/reset",
        json={"task_id": task_id, "seed": seed},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def env_step(action: str) -> Dict[str, Any]:
    resp = requests.post(
        f"{ENV_BASE_URL}/step",
        json={"action": action},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def env_state() -> Dict[str, Any]:
    resp = requests.get(f"{ENV_BASE_URL}/state", timeout=10)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# LLM agent
# ---------------------------------------------------------------------------

def build_user_prompt(
    step: int,
    observation: Dict[str, Any],
    last_reward: float,
    history: List[str],
    available_actions: List[str],
) -> str:
    history_block = "\n".join(history[-5:]) if history else "None"
    obs_str = json.dumps(observation, indent=2)
    actions_str = "\n".join(f"  - {a}" for a in available_actions)

    return textwrap.dedent(f"""
        Step: {step}
        Last reward: {last_reward:.2f}

        Current System State:
        {obs_str}

        Available actions (use EXACTLY as written):
        {actions_str}

        Previous steps:
        {history_block}

        Output ONLY the action string for your next move.
    """).strip()


def get_agent_action(
    client: OpenAI,
    step: int,
    observation: Dict[str, Any],
    last_reward: float,
    history: List[str],
    available_actions: List[str],
) -> str:
    user_prompt = build_user_prompt(step, observation, last_reward, history, available_actions)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        # Clean up — agent should output exactly one action
        text = text.split("\n")[0].strip()
        return text if text else "NOOP"
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return "NOOP"


# ---------------------------------------------------------------------------
# Single task runner
# ---------------------------------------------------------------------------

def run_task(client: OpenAI, task_id: str) -> Dict[str, Any]:
    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    # Reset environment
    reset_result = env_reset(task_id, seed=42)
    available_actions: List[str] = reset_result.get("available_actions", [])
    max_steps: int = reset_result.get("max_steps", MAX_STEPS)
    observation: Dict[str, Any] = reset_result.get("observation", {})

    history: List[str] = []
    rewards: List[float] = []
    last_reward: float = 0.0
    steps_taken: int = 0
    done: bool = False
    success: bool = False
    final_score: float = 0.0

    for step in range(1, max_steps + 1):
        if done:
            break

        # Get action from LLM
        action = get_agent_action(
            client=client,
            step=step,
            observation=observation,
            last_reward=last_reward,
            history=history,
            available_actions=available_actions,
        )

        # Execute action in environment
        error_msg = "none"
        try:
            step_result = env_step(action)
            reward: float = step_result.get("reward", 0.0)
            done = step_result.get("done", False)
            observation = step_result.get("observation", observation)
            info = step_result.get("info", {})
            if not info.get("action_valid", True):
                error_msg = info.get("message", "invalid_action")
        except Exception as e:
            reward = 0.0
            error_msg = str(e)
            print(f"[DEBUG] Step error: {e}", flush=True)

        rewards.append(reward)
        last_reward = reward
        steps_taken = step

        log_step(step=step, action=action, reward=reward, done=done, error=error_msg)

        history.append(
            f"step={step} action={action} reward={reward:.2f} done={done}"
        )

        if done and reward >= 1.0:
            success = True

    final_score = max(rewards) if rewards else 0.0
    # Use final cumulative / normalized score
    if rewards:
        final_score = sum(rewards) / len(rewards)
        # Bonus for task completion
        if success:
            final_score = min(1.0, final_score + 0.2)

    log_end(
        success=success,
        steps=steps_taken,
        score=final_score,
        rewards=rewards,
    )

    return {
        "task_id": task_id,
        "success": success,
        "steps": steps_taken,
        "score": final_score,
        "rewards": rewards,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    all_results = []
    total_score = 0.0

    for task_id in TASK_NAMES:
        print(f"\n{'='*60}", flush=True)
        print(f"Running task: {task_id}", flush=True)
        print(f"{'='*60}", flush=True)

        result = run_task(client, task_id)
        all_results.append(result)
        total_score += result["score"]

        # Brief pause between tasks
        time.sleep(2)

    # Summary
    print(f"\n{'='*60}", flush=True)
    print("BENCHMARK SUMMARY", flush=True)
    print(f"{'='*60}", flush=True)
    for r in all_results:
        status = "✓ PASS" if r["success"] else "✗ FAIL"
        print(
            f"{status} | {r['task_id']:<30} score={r['score']:.3f} steps={r['steps']}",
            flush=True,
        )
    avg = total_score / len(TASK_NAMES)
    print(f"\nOverall Average Score: {avg:.3f}", flush=True)


if __name__ == "__main__":
    main()