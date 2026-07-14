#!/usr/bin/env python3
import ast
import copy
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Queue
from typing import Dict, Optional, Tuple, List
from urllib import error as urlerror
from urllib import request as urlrequest

from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_CANDIDATE_NAMES = (
    os.environ.get("STRATEGY_TEMPLATE_PATH", "").strip(),
    "Script_template.py",
    "Script_termplate.py",
)


def resolve_template_path() -> Path:
    for name in TEMPLATE_CANDIDATE_NAMES:
        if not name:
            continue
        candidate = Path(name)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        if candidate.exists():
            return candidate
    return BASE_DIR / "Script_template.py"


TEMPLATE_PATH = resolve_template_path()
RUNTIME_PATH = BASE_DIR / "template_runtime.py"
PROMPTS_PATH = BASE_DIR / "prompts.txt"

GENERATED_DIR = BASE_DIR / "generated_strategies"
LOG_DIR = BASE_DIR / "run_logs"
STATE_DIR = BASE_DIR / "agent_state"
STATE_FILE = STATE_DIR / "jobs_state.json"

GENERATED_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")
OPENROUTER_REASONING_EFFORT = os.environ.get("OPENROUTER_REASONING_EFFORT", "").strip()
OPENROUTER_TEMPERATURE = float(os.environ.get("OPENROUTER_TEMPERATURE", "0.1"))
OPENROUTER_MUTATOR_TEMPERATURE = float(os.environ.get("OPENROUTER_MUTATOR_TEMPERATURE", "0.5"))
OPENROUTER_MAX_COMPLETION_TOKENS = int(os.environ.get("OPENROUTER_MAX_COMPLETION_TOKENS", "10000"))
OPENROUTER_TIMEOUT_SECONDS = int(os.environ.get("OPENROUTER_TIMEOUT_SECONDS", "180"))
OPENROUTER_HTTP_REFERER = os.environ.get("OPENROUTER_HTTP_REFERER", "")
OPENROUTER_APP_NAME = os.environ.get("OPENROUTER_APP_NAME", "strategy-agent")

BACKTEST_TIMEOUT = int(os.environ.get("BACKTEST_TIMEOUT_SECONDS", "1200"))

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_ALLOWED_USER_ID = int(os.environ["TELEGRAM_ALLOWED_USER_ID"])

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("agent")

PROMPT_KEY_ALIASES = {
    "base prompt": "base",
    "indicator mutator prompt": "indicator_mutator",
    "trigger mutator prompt": "trigger_mutator",
    "ind mutator prompt": "indicator_mutator",
    "trig mutator prompt": "trigger_mutator",
    "base_prompt": "base",
    "indicator_mutator_prompt": "indicator_mutator",
    "trigger_mutator_prompt": "trigger_mutator",
    "ind_mutator_prompt": "indicator_mutator",
    "trig_mutator_prompt": "trigger_mutator",
    "indicator mutator": "indicator_mutator",
    "trigger mutator": "trigger_mutator",
}

REQUIRED_PROMPT_KEYS = ("base", "indicator_mutator", "trigger_mutator")

REQUIRED_TEMPLATE_MARKERS = (
    "# <<<BEGIN_IDEA_DESCRIPTION>>>",
    "# <<<END_IDEA_DESCRIPTION>>>",
    "# <<<BEGIN_PARAM_GRID>>>",
    "# <<<END_PARAM_GRID>>>",
    "# <<<BEGIN_CUSTOM_FUNCTIONS>>>",
    "# <<<END_CUSTOM_FUNCTIONS>>>",
    "# <<<BEGIN_INDICATOR_BLOCK>>>",
    "# <<<END_INDICATOR_BLOCK>>>",
    "# <<<BEGIN_ENTRY_BLOCK>>>",
    "# <<<END_ENTRY_BLOCK>>>",
)

MUTATION_OPTIONS_BEGIN = "<<<MUTATION_OPTIONS>>>"
MUTATION_OPTIONS_END = "<<<END_MUTATION_OPTIONS>>>"

TERMINAL_STEP_STATUSES = {"success", "failed", "skipped"}
TERMINAL_JOB_STATUSES = {"completed", "aborted"}

# Canonical regime order (matches template_runtime.py REGIME_ORDER)
REGIME_ORDER = [
    "ranging_low_vol",
    "ranging_high_vol",
    "weak_trend_low_vol",
    "weak_trend_high_vol",
    "strong_trend_low_vol",
    "strong_trend_high_vol",
]

job_queue: "Queue[IdeaJob]" = Queue()
STATE_LOCK = threading.Lock()
QUEUE_LOCK = threading.Lock()
QUEUED_OR_RUNNING_JOB_IDS = set()


@dataclass
class IdeaJob:
    id: str
    idea_text: str
    source: str
    chat_id: Optional[int] = None
    base_name: str = ""


@dataclass
class StrategyBlocks:
    idea_desc: str
    param_grid: str
    custom_funcs: str
    indicator_block: str
    entry_block: str

    def to_tagged_text(self) -> str:
        custom_text = self.custom_funcs.strip() or "pass"
        return (
            "<<<IDEA_DESCRIPTION>>>\n"
            f"{self.idea_desc}\n"
            "<<<END_IDEA_DESCRIPTION>>>\n\n"
            "<<<ENTRY_PARAM_GRID>>>\n"
            f"{self.param_grid}\n"
            "<<<END_ENTRY_PARAM_GRID>>>\n\n"
            "<<<CUSTOM_FUNCTIONS>>>\n"
            f"{custom_text}\n"
            "<<<END_CUSTOM_FUNCTIONS>>>\n\n"
            "<<<INDICATOR_BLOCK>>>\n"
            f"{self.indicator_block.strip()}\n"
            "<<<END_INDICATOR_BLOCK>>>\n\n"
            "<<<ENTRY_BLOCK>>>\n"
            f"{self.entry_block.strip()}\n"
            "<<<END_ENTRY_BLOCK>>>"
        )


@dataclass
class LLMResult:
    blocks: StrategyBlocks
    raw_text: str


def _normalize_heading(text: str) -> str:
    return re.sub(r"[\s:]+", " ", (text or "").strip().lower()).replace(" ", "_").replace("-", "_")


def verify_environment() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        logger.error("CRITICAL: 'pyarrow' is not installed. Pandas cannot read Parquet files.")
        logger.error("Please run: pip install pyarrow")
        sys.exit(1)

    if not TEMPLATE_PATH.exists():
        logger.error(
            "CRITICAL: Template file not found. Checked: %s",
            ", ".join(
                str((BASE_DIR / n) if n and not Path(n).is_absolute() else n)
                for n in TEMPLATE_CANDIDATE_NAMES
                if n
            ),
        )
        sys.exit(1)

    if not RUNTIME_PATH.exists():
        logger.error("CRITICAL: template_runtime.py not found at %s", RUNTIME_PATH)
        sys.exit(1)

    if not PROMPTS_PATH.exists():
        logger.error("CRITICAL: prompts.txt not found at %s", PROMPTS_PATH)
        sys.exit(1)

    if OPENROUTER_TEMPERATURE < 0 or OPENROUTER_MUTATOR_TEMPERATURE < 0:
        logger.error("CRITICAL: OPENROUTER_TEMPERATURE and OPENROUTER_MUTATOR_TEMPERATURE must be >= 0")
        sys.exit(1)

    if OPENROUTER_MAX_COMPLETION_TOKENS < 1:
        logger.error("CRITICAL: OPENROUTER_MAX_COMPLETION_TOKENS must be >= 1")
        sys.exit(1)

    if BACKTEST_TIMEOUT < 20:
        logger.error("CRITICAL: BACKTEST_TIMEOUT_SECONDS is too low")
        sys.exit(1)

    template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    missing_markers = [m for m in REQUIRED_TEMPLATE_MARKERS if m not in template_text]
    if missing_markers:
        logger.error("CRITICAL: Template is missing required markers: %s", missing_markers)
        sys.exit(1)

    try:
        compile(template_text, str(TEMPLATE_PATH), "exec")
    except SyntaxError as exc:
        logger.error("CRITICAL: Template does not compile: %s", exc)
        sys.exit(1)


def load_prompts() -> Dict[str, str]:
    text = PROMPTS_PATH.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    sections: Dict[str, list] = {}
    current_key = None

    for raw_line in text.split("\n"):
        stripped = raw_line.strip()
        heading_key = PROMPT_KEY_ALIASES.get(stripped.lower().rstrip(":"))
        if heading_key is None:
            heading_key = PROMPT_KEY_ALIASES.get(_normalize_heading(stripped))
        if heading_key is not None:
            current_key = heading_key
            sections.setdefault(current_key, [])
            continue
        if current_key is not None:
            sections[current_key].append(raw_line)

    prompts = {k: "\n".join(v).strip() for k, v in sections.items()}
    missing = [k for k in REQUIRED_PROMPT_KEYS if not prompts.get(k)]
    if missing:
        raise ValueError(
            f"prompts.txt is missing required sections: {missing}. "
            f"Expected headings matching: Base Prompt, Indicator Mutator Prompt, Trigger Mutator Prompt."
        )
    return prompts


def validate_mutation_prompt_markers(prompts: Dict[str, str]) -> None:
    for key in ("indicator_mutator", "trigger_mutator"):
        prompt = prompts.get(key, "")
        if MUTATION_OPTIONS_BEGIN not in prompt or MUTATION_OPTIONS_END not in prompt:
            raise ValueError(
                f"Prompt '{key}' must contain {MUTATION_OPTIONS_BEGIN} ... {MUTATION_OPTIONS_END}"
            )


verify_environment()
PROMPTS = load_prompts()
validate_mutation_prompt_markers(PROMPTS)
BASE_PROMPT = PROMPTS["base"]
IND_MUTATOR_PROMPT = PROMPTS["indicator_mutator"]
TRIG_MUTATOR_PROMPT = PROMPTS["trigger_mutator"]


def _split_numbered_choices(text: str) -> List[str]:
    pattern = re.compile(r"((?:^\d+\.\s+.*(?:\n(?!\d+\.\s).*)*\n?)+)", re.MULTILINE)
    match = pattern.search(text)
    if not match:
        return []
    list_block = match.group(1)
    choices = re.split(r"(?=^\d+\.\s+)", list_block, flags=re.MULTILINE)
    return [c.strip() for c in choices if c.strip()]


def _extract_tagged_mutation_options(prompt: str) -> str:
    pattern = re.compile(
        rf"{re.escape(MUTATION_OPTIONS_BEGIN)}\s*(.*?)\s*{re.escape(MUTATION_OPTIONS_END)}",
        re.DOTALL,
    )
    match = pattern.search(prompt)
    if not match:
        raise ValueError(
            f"Prompt is missing required tagged mutation options block: "
            f"{MUTATION_OPTIONS_BEGIN} ... {MUTATION_OPTIONS_END}"
        )
    block = match.group(1).strip()
    if not block:
        raise ValueError("Tagged mutation options block is empty")
    return block


def extract_numbered_choices(prompt: str, *, require_tagged_options: bool = False) -> List[str]:
    source = prompt
    if require_tagged_options or MUTATION_OPTIONS_BEGIN in prompt or MUTATION_OPTIONS_END in prompt:
        source = _extract_tagged_mutation_options(prompt)
    return _split_numbered_choices(source)


INDICATOR_MUTATION_CHOICES = extract_numbered_choices(
    IND_MUTATOR_PROMPT,
    require_tagged_options=True,
)
TRIGGER_MUTATION_CHOICES = extract_numbered_choices(
    TRIG_MUTATOR_PROMPT,
    require_tagged_options=True,
)


def build_execution_plan() -> List[dict]:
    plan: List[dict] = [
        {
            "key": "base",
            "label": "Base Strategy",
            "kind": "base",
            "prompt_key": "base",
            "temperature": "base",
            "filename_suffix": "_base.py",
            "needs_base": False,
        }
    ]

    for idx in range(1, len(INDICATOR_MUTATION_CHOICES) + 1):
        plan.append(
            {
                "key": f"ind_{idx:02d}",
                "label": f"Indicator Mutation {idx}/{len(INDICATOR_MUTATION_CHOICES)}",
                "kind": "solo_indicator",
                "prompt_key": "indicator_mutator",
                "temperature": "mutator",
                "filename_suffix": f"_ind_{idx:02d}.py",
                "indicator_idx": idx,
                "needs_base": True,
            }
        )

    for idx in range(1, len(TRIGGER_MUTATION_CHOICES) + 1):
        plan.append(
            {
                "key": f"trig_{idx:02d}",
                "label": f"Trigger Mutation {idx}/{len(TRIGGER_MUTATION_CHOICES)}",
                "kind": "solo_trigger",
                "prompt_key": "trigger_mutator",
                "temperature": "mutator",
                "filename_suffix": f"_trig_{idx:02d}.py",
                "trigger_idx": idx,
                "needs_base": True,
            }
        )

    return plan


EXECUTION_PLAN = build_execution_plan()
STEP_ORDER = [x["key"] for x in EXECUTION_PLAN]
STEP_META = {x["key"]: x for x in EXECUTION_PLAN}


def build_step_filename(base_name: str, step_key: str) -> str:
    meta = STEP_META[step_key]
    return f"{base_name}{meta['filename_suffix']}"


def create_default_steps(base_name: str) -> dict:
    steps = {}
    for step_key in STEP_ORDER:
        meta = STEP_META[step_key]
        steps[step_key] = {
            "status": "pending",
            "label": meta["label"],
            "filename": build_step_filename(base_name, step_key),
            "signature": "",
            "error": "",
            "summary": "",
            "started_at": "",
            "finished_at": "",
        }
    return steps


def default_state() -> dict:
    return {"version": 3, "jobs": []}


def normalize_job_record(rec: dict) -> dict:
    rec = dict(rec)
    rec.setdefault("id", "")
    rec.setdefault("idea_text", "")
    rec.setdefault("source", "telegram")
    rec.setdefault("chat_id", None)
    rec.setdefault("base_name", "")
    rec.setdefault("status", "queued")
    rec.setdefault("created_at", "")
    rec.setdefault("updated_at", "")
    rec.setdefault("base_blocks_text", "")
    rec.setdefault("variant_blocks", {})
    rec.setdefault("seen_signatures", [])
    rec.setdefault("last_error", "")
    rec.setdefault("plan_version", 3)

    base_name = rec.get("base_name", "")
    existing_steps = rec.get("steps") or {}
    normalized_steps = create_default_steps(base_name)

    if isinstance(existing_steps, dict):
        for step_key, step_data in existing_steps.items():
            if step_key in normalized_steps and isinstance(step_data, dict):
                normalized_steps[step_key].update(step_data)

    for step_key in STEP_ORDER:
        if not normalized_steps[step_key].get("filename"):
            normalized_steps[step_key]["filename"] = build_step_filename(base_name, step_key)

    rec["steps"] = normalized_steps
    rec.pop("gate", None)
    return rec


def _read_state_unlocked() -> dict:
    if not STATE_FILE.exists():
        return default_state()
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default_state()
        jobs = data.get("jobs", [])
        if not isinstance(jobs, list):
            jobs = []
        data["jobs"] = [normalize_job_record(rec) for rec in jobs if isinstance(rec, dict)]
        data["version"] = 3
        return data
    except Exception as exc:
        logger.error("Failed to read state file %s: %s", STATE_FILE, exc)
        return default_state()


def _write_state_unlocked(state: dict) -> None:
    tmp_path = STATE_FILE.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(STATE_FILE)


def mutate_state(mutator):
    with STATE_LOCK:
        state = _read_state_unlocked()
        result = mutator(state)
        _write_state_unlocked(state)
        return result


def read_state_copy() -> dict:
    with STATE_LOCK:
        return copy.deepcopy(_read_state_unlocked())


def ensure_state_file_exists() -> None:
    mutate_state(lambda state: None)


def get_job_record(job_id: str) -> Optional[dict]:
    state = read_state_copy()
    for rec in state["jobs"]:
        if rec.get("id") == job_id:
            return rec
    return None


def update_job_record(job_id: str, updater):
    def _mut(state: dict):
        for rec in state["jobs"]:
            if rec.get("id") == job_id:
                result = updater(rec)
                rec["updated_at"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
                return result
        raise KeyError(f"Job not found: {job_id}")

    return mutate_state(_mut)


def create_job_record(job: IdeaJob) -> dict:
    return {
        "id": job.id,
        "idea_text": job.idea_text,
        "source": job.source,
        "chat_id": job.chat_id,
        "base_name": job.base_name,
        "status": "queued",
        "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "updated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "base_blocks_text": "",
        "variant_blocks": {},
        "seen_signatures": [],
        "steps": create_default_steps(job.base_name),
        "last_error": "",
        "plan_version": 3,
    }


def persist_new_job(job: IdeaJob) -> None:
    def _mut(state: dict):
        if any(rec.get("id") == job.id for rec in state["jobs"]):
            raise ValueError(f"Job id already exists: {job.id}")
        state["jobs"].append(create_job_record(job))

    mutate_state(_mut)


def recover_interrupted_jobs() -> Tuple[int, int]:
    recovered_jobs = 0
    recovered_steps = 0

    def _mut(state: dict):
        nonlocal recovered_jobs, recovered_steps
        for idx, rec in enumerate(state["jobs"]):
            normalized = normalize_job_record(rec)
            state["jobs"][idx] = normalized
            rec = normalized

            if rec.get("status") == "running":
                rec["status"] = "queued"
                recovered_jobs += 1

            for step_key in STEP_ORDER:
                step = rec["steps"][step_key]
                if step.get("status") == "running":
                    step_path = GENERATED_DIR / step.get("filename", "")
                    step["status"] = "generated" if step_path.exists() else "pending"
                    recovered_steps += 1
                elif step.get("status") == "generated":
                    step_path = GENERATED_DIR / step.get("filename", "")
                    if not step_path.exists():
                        step["status"] = "pending"

    mutate_state(_mut)
    return recovered_jobs, recovered_steps


def job_record_to_idea_job(rec: dict) -> IdeaJob:
    return IdeaJob(
        id=rec["id"],
        idea_text=rec["idea_text"],
        source=rec.get("source", "telegram"),
        chat_id=rec.get("chat_id"),
        base_name=rec.get("base_name", ""),
    )


def queue_job_if_needed(job: IdeaJob) -> bool:
    with QUEUE_LOCK:
        if job.id in QUEUED_OR_RUNNING_JOB_IDS:
            return False
        QUEUED_OR_RUNNING_JOB_IDS.add(job.id)
        job_queue.put(job)
        return True


def release_job_queue_slot(job_id: str) -> None:
    with QUEUE_LOCK:
        QUEUED_OR_RUNNING_JOB_IDS.discard(job_id)


def get_resumable_job_records() -> List[dict]:
    state = read_state_copy()
    return [rec for rec in state.get("jobs", []) if rec.get("status") not in TERMINAL_JOB_STATUSES]


def enqueue_resumable_jobs() -> int:
    count = 0
    for rec in get_resumable_job_records():
        if queue_job_if_needed(job_record_to_idea_job(rec)):
            count += 1
    return count


def count_job_outcomes(rec: dict) -> Tuple[int, int, int]:
    steps = rec.get("steps", {})
    success_count = sum(1 for step in steps.values() if step.get("status") == "success")
    failure_count = sum(1 for step in steps.values() if step.get("status") == "failed")
    skipped_count = sum(1 for step in steps.values() if step.get("status") == "skipped")
    return success_count, failure_count, skipped_count


def read_template_text() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def ensure_runtime_available_for_generated_scripts() -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    target = GENERATED_DIR / RUNTIME_PATH.name
    if not target.exists() or target.read_bytes() != RUNTIME_PATH.read_bytes():
        shutil.copy2(RUNTIME_PATH, target)


def normalize_generated_code_imports(code: str) -> str:
    code = re.sub(
        r"(?m)^\s*from\s+backtesting\.lib\s+import\s+crossunder\s*,\s*crossover\s*$",
        "from template_runtime import crossover, crossunder",
        code,
    )
    code = re.sub(
        r"(?m)^\s*from\s+backtesting\.lib\s+import\s+crossover\s*,\s*crossunder\s*$",
        "from template_runtime import crossover, crossunder",
        code,
    )
    code = re.sub(
        r"(?m)^\s*from\s+backtesting\.lib\s+import\s+crossunder\s*$",
        "from template_runtime import crossunder",
        code,
    )
    if re.search(r"(?m)^\s*import\s+pandas\s+as\s+pd\s*$", code) is None:
        code, count = re.subn(
            r"(?m)^(\s*import\s+numpy\s+as\s+np\s*)$",
            r"\1\nimport pandas as pd",
            code,
            count=1,
        )
        if count == 0:
            code = "import pandas as pd\n" + code
    return code


def _select_prompt_choice(prompt: str, choice_index: Optional[int]) -> str:
    if choice_index is None:
        return prompt

    options_block = _extract_tagged_mutation_options(prompt)
    choices = _split_numbered_choices(options_block)
    if not choices:
        raise ValueError("No numbered choices found inside tagged mutation options block")
    if choice_index < 1 or choice_index > len(choices):
        raise ValueError(f"Requested choice {choice_index} but only {len(choices)} choices exist")

    selected_choice = choices[choice_index - 1]
    selected_clean = re.sub(r"^\d+\.\s*", "", selected_choice).strip()

    pattern = re.compile(
        rf"{re.escape(MUTATION_OPTIONS_BEGIN)}\s*.*?\s*{re.escape(MUTATION_OPTIONS_END)}",
        re.DOTALL,
    )
    updated, count = pattern.subn(selected_clean, prompt, count=1)
    if count != 1:
        raise ValueError("Failed to replace tagged mutation options block")
    return updated


def render_prompt(
    prompt_template: str,
    *,
    idea_text: str = "",
    base_blocks_text: str = "",
    choice_index: Optional[int] = None,
) -> str:
    rendered = prompt_template
    template_text = read_template_text()
    replacements = {
        "{INSERT_IDEA_HERE}": idea_text,
        "{INSERT_FULL_TEMPLATE_CODE_HERE}": template_text,
        "{INSERT_BASE_BLOCKS_HERE}": base_blocks_text,
        "{idea}": idea_text,
        "{base_blocks}": base_blocks_text,
        "{template}": template_text,
    }
    for old, new in replacements.items():
        rendered = rendered.replace(old, new)
    if choice_index is not None:
        rendered = _select_prompt_choice(rendered, choice_index)
    return rendered


def slugify(text: str, max_len: int = 60) -> str:
    text = " ".join((text or "").split()).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text[:max_len].rstrip("-") or "idea"


def strip_code_fences(text: str) -> str:
    text = (text or "").replace("\ufeff", "").strip()
    text = re.sub(r"^```(?:python)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def clean_python_snippet(text: str, *, allow_empty: bool = False) -> str:
    cleaned = textwrap.dedent(strip_code_fences(text)).strip()
    if not cleaned and not allow_empty:
        raise ValueError("Required Python block is empty")
    return cleaned


def prepare_python_block(text: str, indent_spaces: int, empty_fallback: str = "pass") -> str:
    cleaned = clean_python_snippet(text, allow_empty=True)
    if not cleaned:
        cleaned = empty_fallback
    if not cleaned:
        return ""
    return textwrap.indent(cleaned, " " * indent_spaces)


def apply_sub_or_raise(pattern: str, repl, text: str, flags: int, label: str) -> str:
    updated, count = re.subn(pattern, repl, text, flags=flags)
    if count != 1:
        raise ValueError(f"Template splice failed for {label}; substitutions={count}")
    return updated


def extract_block(text: str, canonical_tag: str, xml_tag: str, *, allow_empty: bool = False) -> str:
    patterns = [
        rf"<<<{re.escape(canonical_tag)}>>>\s*(.*?)\s*<<<END_{re.escape(canonical_tag)}>>>",
        rf"<{re.escape(xml_tag)}>\s*(.*?)\s*</{re.escape(xml_tag)}>",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            value = m.group(1).strip()
            if not allow_empty and not value:
                raise ValueError(f"Empty block for {canonical_tag}")
            return value
    raise ValueError(f"Missing block for {canonical_tag}")


def sanitize_idea_description(text: str) -> str:
    text = " ".join((text or "").split()).strip()
    text = text.replace("<", "(").replace(">", ")")
    text = text.replace('"', "'")
    return text or "Unspecified trading idea"


def _coerce_number(value):
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not allowed in param grid: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        s = value.strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d+\.\d+", s):
            f = float(s)
            return int(f) if f.is_integer() else f
    raise ValueError(f"Non-numeric param value: {value!r}")


def _parse_param_values(raw_value: str):
    raw_value = raw_value.strip()
    if not raw_value:
        return [0]

    if raw_value.startswith("[") and raw_value.endswith("]"):
        parsed = ast.literal_eval(raw_value)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected list in param grid, got: {raw_value}")
        return [_coerce_number(v) for v in parsed] or [0]

    parts = [p.strip() for p in raw_value.split(",") if p.strip()]
    if not parts:
        return [0]
    return [_coerce_number(p) for p in parts]


def normalize_param_grid(raw: str) -> str:
    raw = strip_code_fences(raw)
    raw = raw.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'").strip()
    data = None

    if raw:
        try:
            if not raw.startswith("{"):
                raise ValueError("Not a JSON object")
            data = json.loads(raw)
        except Exception:
            try:
                if raw.startswith("{") and raw.endswith("}"):
                    data = ast.literal_eval(raw)
            except Exception:
                data = None

    parsed = {}

    if isinstance(data, dict):
        for key in ("p1", "p2", "p3", "p4"):
            value = data.get(key, [0])
            if value in (None, "", []):
                value = [0]
            if not isinstance(value, list):
                value = [value]
            parsed[key] = [_coerce_number(v) for v in value] or [0]
    else:
        for line in raw.splitlines():
            line = line.strip().rstrip(",")
            if not line or line in {"{", "}"}:
                continue
            line = re.sub(r"^['\"]?(p[1-4])['\"]?\s*[:=]\s*", r"\1: ", line)
            m = re.match(r"^(p[1-4])\s*:\s*(.+)$", line)
            if not m:
                continue
            key, value_text = m.group(1), m.group(2).strip()
            parsed[key] = _parse_param_values(value_text)

    clean = {}
    for key in ("p1", "p2", "p3", "p4"):
        values = parsed.get(key, [0])
        if not values:
            values = [0]
        clean[key] = list(dict.fromkeys(values))

    return json.dumps(clean, indent=4)


def parse_strategy_blocks(text: str) -> StrategyBlocks:
    return StrategyBlocks(
        idea_desc=sanitize_idea_description(
            extract_block(text, "IDEA_DESCRIPTION", "idea_description")
        ),
        param_grid=normalize_param_grid(
            extract_block(text, "ENTRY_PARAM_GRID", "entry_param_grid")
        ),
        custom_funcs=clean_python_snippet(
            extract_block(text, "CUSTOM_FUNCTIONS", "custom_functions", allow_empty=True),
            allow_empty=True,
        ),
        indicator_block=clean_python_snippet(
            extract_block(text, "INDICATOR_BLOCK", "indicator_block")
        ),
        entry_block=clean_python_snippet(
            extract_block(text, "ENTRY_BLOCK", "entry_block")
        ),
    )


def _parse_wrapped_function_body(label: str, body: str):
    cleaned = clean_python_snippet(body, allow_empty=True) or "pass"
    wrapped = f"def _tmp(self):\n{textwrap.indent(cleaned, '    ')}\n"
    module = ast.parse(wrapped, filename=f"<{label}>", mode="exec")
    fn = module.body[0]
    return fn.body


def validate_custom_functions(custom_funcs: str) -> None:
    cleaned = clean_python_snippet(custom_funcs, allow_empty=True)
    if not cleaned or cleaned == "pass":
        return
    module = ast.parse(cleaned, filename="<custom_functions>", mode="exec")
    for node in module.body:
        if not isinstance(node, ast.FunctionDef):
            raise ValueError("custom_functions may contain only top-level function definitions")


def _is_self_ind_target(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute):
        return (
            isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr.startswith("ind_")
        )
    if isinstance(node, ast.Tuple):
        return bool(node.elts) and all(_is_self_ind_target(elt) for elt in node.elts)
    return False


def _is_self_I_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and node.func.attr == "I"
    )


def validate_indicator_block(indicator_block: str) -> None:
    body_nodes = _parse_wrapped_function_body("indicator_block", indicator_block)
    for stmt in body_nodes:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Assign):
            if not _is_self_I_call(stmt.value):
                raise ValueError(f"indicator_block right side must be self.I(...). Found: {ast.unparse(stmt.value)}")
            for target in stmt.targets:
                if not _is_self_ind_target(target):
                    raise ValueError(f"indicator_block left side must start with self.ind_. Found: {ast.unparse(target)}")
            continue
        raise ValueError(
            f"indicator_block may contain only self.ind_* = self.I(...) assignments or pass. Found: {type(stmt).__name__}"
        )


def validate_entry_block(entry_block: str) -> None:
    body_nodes = _parse_wrapped_function_body("entry_block", entry_block)
    banned_types = (
        ast.Import,
        ast.ImportFrom,
        ast.ClassDef,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.Lambda,
    )
    for node in ast.walk(ast.Module(body=body_nodes, type_ignores=[])):
        if isinstance(node, banned_types):
            raise ValueError("entry_block contains a forbidden Python structure")


def validate_strategy_blocks(blocks: StrategyBlocks) -> None:
    if not blocks.idea_desc:
        raise ValueError("idea_desc is empty")

    banned_anywhere = [
        r"^\s*import\s+",
        r"^\s*from\s+.+\s+import\s+",
        r"^\s*class\s+",
        r"```",
    ]
    for field_name in ("custom_funcs", "indicator_block", "entry_block"):
        value = getattr(blocks, field_name)
        for pattern in banned_anywhere:
            if re.search(pattern, value, flags=re.MULTILINE):
                raise ValueError(f"{field_name} contains a forbidden structure")

    if re.search(r"\bself\.buy\s*\(", blocks.entry_block):
        raise ValueError("entry_block contains self.buy(); use self.enter_long()")
    if re.search(r"\bself\.sell\s*\(", blocks.entry_block):
        raise ValueError("entry_block contains self.sell(); use self.enter_short()")
    if re.search(r"\bself\.I\s*\(", blocks.entry_block):
        raise ValueError("entry_block may not instantiate indicators")
    if re.search(r"\bself\.enter_long\s*\(", blocks.indicator_block):
        raise ValueError("indicator_block may not place orders")
    if re.search(r"\bself\.enter_short\s*\(", blocks.indicator_block):
        raise ValueError("indicator_block may not place orders")
    if re.search(r"\bself\.buy\s*\(", blocks.indicator_block):
        raise ValueError("indicator_block may not place orders")
    if re.search(r"\bself\.sell\s*\(", blocks.indicator_block):
        raise ValueError("indicator_block may not place orders")
    # Guard against p5+ which don't exist as class attributes on StrategyTemplate
    for field_name in ("indicator_block", "entry_block"):
        value = getattr(blocks, field_name)
        bad_params = re.findall(r'\bself\.(p[5-9]\d*|p\d{2,})\b', value)
        if bad_params:
            raise ValueError(
                f"{field_name} references undefined template parameter(s): "
                f"{sorted(set(bad_params))}. Only self.p1, self.p2, self.p3, self.p4 are valid."
            )

    validate_custom_functions(blocks.custom_funcs)
    validate_indicator_block(blocks.indicator_block)
    validate_entry_block(blocks.entry_block)


def blocks_signature(blocks: StrategyBlocks) -> str:
    payload = {
        "idea_desc": blocks.idea_desc.strip(),
        "param_grid": json.loads(blocks.param_grid),
        "custom_funcs": clean_python_snippet(blocks.custom_funcs, allow_empty=True),
        "indicator_block": clean_python_snippet(blocks.indicator_block, allow_empty=True),
        "entry_block": clean_python_snippet(blocks.entry_block, allow_empty=True),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def send_telegram_text(chat_id: Optional[int], text: str) -> None:
    if not chat_id:
        return
    payload = json.dumps({"chat_id": chat_id, "text": text[:4000]}).encode("utf-8")
    req = urlrequest.Request(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urlrequest.urlopen(req, timeout=15)
    except Exception as exc:
        logger.error("TELEGRAM SEND FAILED: %s", exc)


def send_telegram_chunks(chat_id: Optional[int], text: str, chunk_size: int = 3800) -> None:
    """Send long text to Telegram in chunks, each ≤ chunk_size chars."""
    if not chat_id or not text:
        return
    lines = text.split("\n")
    chunk = ""
    for line in lines:
        candidate = (chunk + "\n" + line).lstrip("\n") if chunk else line
        if len(candidate) > chunk_size:
            if chunk:
                send_telegram_text(chat_id, chunk)
            chunk = line
        else:
            chunk = candidate
    if chunk:
        send_telegram_text(chat_id, chunk)


def _replace_marker_block(template: str, begin_name: str, end_name: str, body: str, label: str) -> str:
    pattern = (
        rf"(^[ \t]*# <<<{re.escape(begin_name)}>>>[ \t]*\n)"
        rf"(.*?)"
        rf"(^[ \t]*# <<<{re.escape(end_name)}>>>[ \t]*$)"
    )
    return apply_sub_or_raise(
        pattern,
        lambda m: f"{m.group(1)}{body.rstrip()}\n{m.group(3)}",
        template,
        flags=re.DOTALL | re.MULTILINE,
        label=label,
    )


def splice_into_template(blocks: StrategyBlocks) -> str:
    template = read_template_text()

    idea_body = f"IDEA_DESCRIPTION = {json.dumps(blocks.idea_desc)}"
    template = _replace_marker_block(
        template, "BEGIN_IDEA_DESCRIPTION", "END_IDEA_DESCRIPTION", idea_body, "idea description",
    )

    param_body = f"ENTRY_PARAM_GRID = {blocks.param_grid}"
    template = _replace_marker_block(
        template, "BEGIN_PARAM_GRID", "END_PARAM_GRID", param_body, "param grid",
    )

    custom_body = prepare_python_block(blocks.custom_funcs, 0, empty_fallback="")
    template = _replace_marker_block(
        template, "BEGIN_CUSTOM_FUNCTIONS", "END_CUSTOM_FUNCTIONS", custom_body, "custom functions",
    )

    indicator_body = prepare_python_block(blocks.indicator_block, 8, empty_fallback="pass")
    template = _replace_marker_block(
        template, "BEGIN_INDICATOR_BLOCK", "END_INDICATOR_BLOCK", indicator_body, "indicator block",
    )

    entry_body = prepare_python_block(blocks.entry_block, 8, empty_fallback="pass")
    template = _replace_marker_block(
        template, "BEGIN_ENTRY_BLOCK", "END_ENTRY_BLOCK", entry_body, "entry block",
    )

    template = normalize_generated_code_imports(template)
    compile(template, "<generated_strategy>", "exec")
    return template


def _build_openrouter_headers() -> Dict[str, str]:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "X-Title": OPENROUTER_APP_NAME,
    }
    if OPENROUTER_HTTP_REFERER:
        headers["HTTP-Referer"] = OPENROUTER_HTTP_REFERER
    return headers


def _extract_openrouter_text(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("OpenRouter returned no choices")

    message = choices[0].get("message") or {}
    content = message.get("content", "")

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        text = "".join(p for p in parts if p.strip())
        if text:
            return text.strip()

    raise ValueError("Unsupported or empty OpenRouter content format")


def call_openrouter(user_prompt: str, temperature: float = OPENROUTER_TEMPERATURE) -> str:
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": user_prompt}],
        "temperature": temperature,
        "max_tokens": OPENROUTER_MAX_COMPLETION_TOKENS,
    }
    if OPENROUTER_REASONING_EFFORT:
        payload["reasoning"] = {"effort": OPENROUTER_REASONING_EFFORT}

    req = urlrequest.Request(
        f"{OPENROUTER_BASE_URL.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=_build_openrouter_headers(),
        method="POST",
    )

    try:
        with urlrequest.urlopen(req, timeout=OPENROUTER_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8")
    except urlerror.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_body)
            err_msg = err_json.get("error", {}).get("message") or err_body
        except Exception:
            err_msg = err_body
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {err_msg}") from exc
    except Exception as exc:
        raise RuntimeError(f"OpenRouter request failed: {exc}") from exc

    try:
        payload = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"OpenRouter returned non-JSON: {exc}") from exc

    if payload.get("error"):
        message = payload["error"].get("message") or str(payload["error"])
        raise RuntimeError(f"OpenRouter API error: {message}")

    return _extract_openrouter_text(payload)


def _make_retry_hint(exc: Exception) -> str:
    msg = str(exc)

    if "custom_funcs contains a forbidden structure" in msg:
        return (
            "CORRECTION REQUIRED — CUSTOM_FUNCTIONS block:\n"
            "Your CUSTOM_FUNCTIONS block contained an import statement, a class definition, "
            "a decorator, or a markdown code fence (```). This block may contain ONLY top-level "
            "`def` function definitions — nothing else.\n"
            "RULES:\n"
            "- NO `import` or `from ... import` lines anywhere in CUSTOM_FUNCTIONS.\n"
            "- NO `class`, NO `@decorator`, NO nested `def` inside another `def`.\n"
            "- NO triple-backtick (```) fences anywhere in your output.\n"
            "- `numpy` is already available as `np`, `pandas` as `pd`. Do NOT import them.\n"
            "- Helper functions `sma`, `ema`, `rsi`, `highest`, `lowest`, `true_range`, "
            "`compute_bar_atr` are already imported. Use them directly.\n"
            "Rewrite CUSTOM_FUNCTIONS so it contains only bare `def my_func(...):` definitions."
        )

    if "custom_functions may contain only top-level function definitions" in msg:
        return (
            "CORRECTION REQUIRED — CUSTOM_FUNCTIONS block:\n"
            "Your CUSTOM_FUNCTIONS block contained a statement that is not a top-level "
            "function definition (e.g. an import, an assignment, a class, or a bare expression).\n"
            "RULES:\n"
            "- Every statement in CUSTOM_FUNCTIONS must be a `def` at column 0.\n"
            "- NO module-level variables, NO imports, NO class bodies.\n"
            "Rewrite CUSTOM_FUNCTIONS so it contains ONLY `def` definitions."
        )

    if "indicator_block contains a forbidden structure" in msg:
        return (
            "CORRECTION REQUIRED — INDICATOR_BLOCK:\n"
            "Your INDICATOR_BLOCK contained an import, class, decorator, markdown fence, or other "
            "forbidden statement. INDICATOR_BLOCK may only contain `self.ind_* = self.I(...)` "
            "assignments.\n"
            "RULES:\n"
            "- NO `import` or `from ... import` anywhere.\n"
            "- NO `class`, NO decorators, NO triple-backtick fences.\n"
            "- Every line must be: `self.ind_<name> = self.I(<func>, <args...>)`\n"
            "Rewrite INDICATOR_BLOCK with only `self.ind_* = self.I(...)` lines."
        )

    if "indicator_block right side must be self.I(...)" in msg:
        return (
            "CORRECTION REQUIRED — INDICATOR_BLOCK:\n"
            f"Validator rejected: {msg}\n"
            "Every assignment in INDICATOR_BLOCK must have `self.I(...)` on the right-hand side.\n"
            "WRONG:  self.ind_x = some_function(...)\n"
            "RIGHT:  self.ind_x = self.I(some_function, self.data.Close, self.p1)\n"
            "Rewrite the offending line so the right side is always `self.I(...)`."
        )

    if "indicator_block left side must start with self.ind" in msg:
        return (
            "CORRECTION REQUIRED — INDICATOR_BLOCK:\n"
            f"Validator rejected: {msg}\n"
            "Every assignment target in INDICATOR_BLOCK must be `self.ind_<something>`.\n"
            "WRONG:  self.my_value = self.I(...)\n"
            "RIGHT:  self.ind_my_value = self.I(...)\n"
            "Rename all indicator variables so they start with `self.ind_`."
        )

    if "indicator_block may contain only" in msg:
        return (
            "CORRECTION REQUIRED — INDICATOR_BLOCK:\n"
            f"Validator rejected: {msg}\n"
            "INDICATOR_BLOCK may ONLY contain `self.ind_* = self.I(...)` assignments or `pass`.\n"
            "Remove any if-statements, loops, function calls, or other logic from this block.\n"
            "All computation must live inside a helper function in CUSTOM_FUNCTIONS."
        )

    if "indicator_block may not place orders" in msg:
        return (
            "CORRECTION REQUIRED — INDICATOR_BLOCK:\n"
            "You placed an order call (self.buy / self.sell / self.enter_long / self.enter_short) "
            "inside INDICATOR_BLOCK. Order placement is ONLY allowed in ENTRY_BLOCK.\n"
            "Move all entry logic to ENTRY_BLOCK and keep INDICATOR_BLOCK for indicator "
            "registration only."
        )

    if "entry_block contains a forbidden structure" in msg or \
       "entry_block contains a forbidden Python structure" in msg:
        return (
            "CORRECTION REQUIRED — ENTRY_BLOCK:\n"
            "Your ENTRY_BLOCK contained a forbidden Python construct.\n"
            "FORBIDDEN in ENTRY_BLOCK:\n"
            "- `import` / `from ... import`\n"
            "- `class` definitions\n"
            "- `def` function definitions\n"
            "- `for` / `while` loops\n"
            "- `with` statements\n"
            "- `try` / `except` blocks\n"
            "- `lambda` expressions\n"
            "ALLOWED: `if`, `elif`, `else`, variable assignments, "
            "`self.enter_long()`, `self.enter_short()`.\n"
            "Move any helper logic into CUSTOM_FUNCTIONS."
        )

    if "entry_block contains self.buy()" in msg:
        return (
            "CORRECTION REQUIRED — ENTRY_BLOCK:\n"
            "You used `self.buy(...)` in ENTRY_BLOCK. This method does not exist.\n"
            "Use `self.enter_long()` to go long. It handles sizing, stop-loss, and take-profit.\n"
            "Replace every `self.buy(...)` call with `self.enter_long()`."
        )

    if "entry_block contains self.sell()" in msg:
        return (
            "CORRECTION REQUIRED — ENTRY_BLOCK:\n"
            "You used `self.sell(...)` in ENTRY_BLOCK. This method does not exist.\n"
            "Use `self.enter_short()` to go short. It handles sizing, stop-loss, and take-profit.\n"
            "Replace every `self.sell(...)` call with `self.enter_short()`."
        )

    if "entry_block may not instantiate indicators" in msg:
        return (
            "CORRECTION REQUIRED — ENTRY_BLOCK:\n"
            "You called `self.I(...)` inside ENTRY_BLOCK. Indicators must be registered in "
            "INDICATOR_BLOCK only.\n"
            "Move the `self.I(...)` call to INDICATOR_BLOCK as `self.ind_<name> = self.I(...)`.\n"
            "Then reference `self.ind_<name>` in ENTRY_BLOCK."
        )

    if "Missing block for" in msg or "Empty block for" in msg:
        return (
            "CORRECTION REQUIRED — missing or empty section tag:\n"
            f"{msg}\n"
            "Your response must contain ALL of the following tagged sections, "
            "each with non-empty content:\n"
            "  <<<IDEA_DESCRIPTION>>> ... <<<END_IDEA_DESCRIPTION>>>\n"
            "  <<<ENTRY_PARAM_GRID>>> ... <<<END_ENTRY_PARAM_GRID>>>\n"
            "  <<<CUSTOM_FUNCTIONS>>> ... <<<END_CUSTOM_FUNCTIONS>>>\n"
            "  <<<INDICATOR_BLOCK>>> ... <<<END_INDICATOR_BLOCK>>>\n"
            "  <<<ENTRY_BLOCK>>> ... <<<END_ENTRY_BLOCK>>>\n"
            "Do NOT omit any section. Do NOT wrap them in markdown code fences (```)."
        )

    if "idea_desc is empty" in msg:
        return (
            "CORRECTION REQUIRED — IDEA_DESCRIPTION is empty.\n"
            "Provide a one-sentence description of the strategy inside "
            "<<<IDEA_DESCRIPTION>>> ... <<<END_IDEA_DESCRIPTION>>>."
        )

    if "param" in msg.lower() and ("grid" in msg.lower() or "p1" in msg or "p2" in msg):
        return (
            "CORRECTION REQUIRED — ENTRY_PARAM_GRID:\n"
            f"{msg}\n"
            "The param grid must be a JSON object with exactly the keys p1, p2, p3, p4.\n"
            "Each value must be a JSON list of numbers. Example:\n"
            '{"p1": [10, 20], "p2": [1.5, 2.0], "p3": [0], "p4": [0]}\n'
            "No strings, no booleans, no nested objects."
        )

    if "Template splice failed" in msg:
        return (
            "CORRECTION REQUIRED — output format:\n"
            f"{msg}\n"
            "Your response must output each block between its exact opening and closing tags.\n"
            "Do NOT add extra content outside the tags. Do NOT use markdown code fences (```).\n"
            "Output only the five tagged sections and nothing else."
        )

    if isinstance(exc, SyntaxError) or "SyntaxError" in type(exc).__name__:
        return (
            "CORRECTION REQUIRED — Python syntax error:\n"
            f"{exc}\n"
            "The code you produced does not parse as valid Python.\n"
            "Check for: mismatched parentheses/brackets, incorrect indentation, "
            "missing colons after `def`/`if`/`for`, or stray characters.\n"
            "Return syntactically valid Python in all three code blocks."
        )

    if isinstance(exc, (ValueError, RuntimeError)) and "OpenRouter" not in msg:
        return (
            f"CORRECTION REQUIRED:\n{type(exc).__name__}: {msg}\n"
            "Fix the specific issue above and return all five tagged sections. "
            "No explanation. No markdown."
        )

    return (
        f"CORRECTION REQUIRED:\n{type(exc).__name__}: {msg}\n"
        "Return corrected blocks only. No explanation. No markdown."
    )


def call_llm_blocks(
    prompt: str,
    temperature: float,
    max_retries: int = 5,
    debug_label: str = "",
) -> LLMResult:
    retry_prompt = prompt

    for attempt in range(1, max_retries + 1):
        raw_text = ""
        if debug_label:
            (LOG_DIR / f"{debug_label}.prompt_attempt{attempt}.txt").write_text(
                retry_prompt,
                encoding="utf-8",
            )

        try:
            raw_text = call_openrouter(retry_prompt, temperature=temperature)
            if not raw_text.strip():
                raise ValueError("Empty response from OpenRouter")

            (LOG_DIR / f"LAST_RAW_LLM_OUTPUT_attempt{attempt}.txt").write_text(
                raw_text, encoding="utf-8"
            )
            if debug_label:
                (LOG_DIR / f"{debug_label}.llm_attempt{attempt}.txt").write_text(
                    raw_text, encoding="utf-8"
                )

            blocks = parse_strategy_blocks(raw_text)
            validate_strategy_blocks(blocks)

            generated_code = splice_into_template(blocks)
            compile(generated_code, "<generated_strategy>", "exec")

            return LLMResult(blocks=blocks, raw_text=raw_text)

        except Exception as exc:
            if raw_text:
                failed_text = raw_text + f"\n\n=== CRASH REASON ===\n{type(exc).__name__}: {exc}\n"
            else:
                failed_text = f"=== CRASH REASON ===\n{type(exc).__name__}: {exc}\n"

            (LOG_DIR / "LAST_FAILED_LLM_OUTPUT.txt").write_text(failed_text, encoding="utf-8")
            if debug_label:
                (LOG_DIR / f"{debug_label}.failed_attempt{attempt}.txt").write_text(
                    failed_text, encoding="utf-8"
                )

            if attempt >= max_retries:
                raise

            logger.warning("LLM format/syntax error on attempt %s: %s", attempt, exc)
            hint = _make_retry_hint(exc)
            retry_prompt = f"{prompt}\n\n---\n{hint}"
            time.sleep(3 * attempt)

    raise RuntimeError("Unreachable retry state")


def save_generation_debug(path: Path, prompt: str, raw_text: str, blocks: StrategyBlocks) -> None:
    stem = path.stem
    (LOG_DIR / f"{stem}.prompt.txt").write_text(prompt, encoding="utf-8")
    (LOG_DIR / f"{stem}.llm.txt").write_text(raw_text, encoding="utf-8")
    (LOG_DIR / f"{stem}.blocks.txt").write_text(blocks.to_tagged_text(), encoding="utf-8")


def run_script_with_heartbeat(job: IdeaJob, label: str, path: Path) -> Tuple[int, str, str]:
    stop_event = threading.Event()
    start_time = time.time()

    def heartbeat() -> None:
        while not stop_event.wait(60):
            elapsed = int(time.time() - start_time)
            send_telegram_text(
                job.chat_id,
                f"{label} still running... {elapsed // 60}m {elapsed % 60}s elapsed",
            )

    hb_thread = threading.Thread(target=heartbeat, daemon=True)
    hb_thread.start()

    try:
        logger.info("Executing %s %s", sys.executable, path)
        env = os.environ.copy()
        pythonpath_parts = [str(BASE_DIR), str(GENERATED_DIR)]
        existing_pythonpath = env.get("PYTHONPATH", "")
        if existing_pythonpath:
            pythonpath_parts.append(existing_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(pythonpath_parts))

        res = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=BACKTEST_TIMEOUT,
            env=env,
        )
        return res.returncode, res.stdout, res.stderr

    except subprocess.TimeoutExpired:
        return -1, "", f"Timeout after {BACKTEST_TIMEOUT}s - script killed."
    except Exception as exc:
        return -1, "", f"Execution failed entirely: {exc}"
    finally:
        stop_event.set()
        hb_thread.join()


def log_run(script_path: Path, rc: int, out: str, err: str) -> None:
    log_path = LOG_DIR / f"{script_path.stem}.log"
    log_path.write_text(
        f"Return code: {rc}\n\nSTDOUT:\n{out}\n\nSTDERR:\n{err}\n",
        encoding="utf-8",
    )


def extract_summary(stdout: str) -> str:
    m = re.search(r"Saved pass/fail summary.*?->\s*(.+)", stdout)
    return m.group(1).strip() if m else ""


# ---------------------------------------------------------------------------
# Results CSV helpers — read the two CSVs and format them for Telegram
# ---------------------------------------------------------------------------

def _safe_float_csv(val, default: float = float("nan")) -> float:
    try:
        return float(val)
    except Exception:
        return default


def _fmt(val, fmt: str = ".2f", fallback: str = "N/A") -> str:
    try:
        f = float(val)
        if f != f:  # nan
            return fallback
        return format(f, fmt)
    except Exception:
        return fallback


def _find_latest_csvs(base_name: str) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Find the most-recently modified overall_summary and regime_profile CSVs
    that belong to this base_name (script stem).  The runtime writes them to
    BASE_DIR/results/ with pattern  {timestamp}_{idea_slug}_overall_summary.csv
    and  …_regime_profile.csv.  We match by mtime (newest wins) so we always
    pick up the freshest run even if prior runs exist.
    """
    results_dir = BASE_DIR / "results"
    if not results_dir.exists():
        # Also try inside generated_strategies/results
        results_dir = GENERATED_DIR / "results"
    if not results_dir.exists():
        return None, None

    overall_candidates = sorted(
        results_dir.glob("*_overall_summary.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    regime_candidates = sorted(
        results_dir.glob("*_regime_profile.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    # Prefer a CSV whose stem shares the timestamp prefix of base_name
    # base_name format: YYYYMMDD_HHMMSS_ffffff_<slug>
    # timestamp portion is the first 3 underscore-separated tokens
    ts_prefix = "_".join(base_name.split("_")[:3])

    def _best(candidates: List[Path]) -> Optional[Path]:
        for p in candidates:
            if ts_prefix in p.stem:
                return p
        # fallback: just return the newest
        return candidates[0] if candidates else None

    return _best(overall_candidates), _best(regime_candidates)


def _read_csv_rows(path: Optional[Path]) -> List[dict]:
    if not path or not path.exists():
        return []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception as exc:
        logger.warning("Could not read CSV %s: %s", path, exc)
        return []


# Emoji lights
_LIGHT = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴", "WHITE": "⚪", "": "⚫"}


def _light(status_light: str) -> str:
    return _LIGHT.get(str(status_light).upper().strip(), "⚫")


def format_overall_summary(rows: List[dict], label: str) -> str:
    """
    Format _overall_summary.csv rows into a readable Telegram block.
    Groups by (Symbol, ExitFamily) and shows the best param combo per group.
    """
    if not rows:
        return f"📊 *{label}* — no summary rows available."

    # Sort: PASS first, then BORDERLINE, then FAIL; within group by oos_pf desc
    status_rank = {"PASS": 0, "BORDERLINE": 1, "FAIL": 2}

    def _sort_key(r):
        sr = status_rank.get(str(r.get("status", "")).upper(), 9)
        oos_pf = _safe_float_csv(r.get("oos_pf"), -999)
        return (sr, -oos_pf)

    rows = sorted(rows, key=_sort_key)

    lines = [f"📊 *{label}* — Overall Summary"]
    lines.append(f"{'Variant':<32} {'S':>2} {'Tot':>5} {'OOS':>5} {'IS PF':>6} {'OOS PF':>6} {'OOS Ret%':>8} {'Profile'}")
    lines.append("─" * 80)

    seen = 0
    for r in rows:
        if seen >= 15:
            lines.append(f"… +{len(rows) - seen} more rows")
            break
        light = _light(r.get("status_light", ""))
        status = str(r.get("status", "?"))
        variant = str(r.get("variant_name", r.get("params", "?")))[:30]
        tot = _fmt(r.get("overall_trades"), ".0f")
        oos = _fmt(r.get("oos_trades"), ".0f")
        is_pf = _fmt(r.get("is_pf"), ".2f")
        oos_pf = _fmt(r.get("oos_pf"), ".2f")
        oos_ret = _fmt(r.get("oos_return_pct"), ".1f") + "%"
        profile = str(r.get("profile_class", ""))[:18]
        fail = str(r.get("fail_reason", "")).strip()
        fail_str = f"  ↳ {fail}" if fail else ""
        lines.append(
            f"{light}{status[:1]} {variant:<30} {tot:>5} {oos:>5} {is_pf:>6} {oos_pf:>6} {oos_ret:>8} {profile}{fail_str}"
        )
        seen += 1

    # Quick pass-rate footer
    total = len(rows)
    n_pass = sum(1 for r in rows if str(r.get("status", "")).upper() == "PASS")
    n_border = sum(1 for r in rows if str(r.get("status", "")).upper() == "BORDERLINE")
    n_fail = total - n_pass - n_border
    lines.append("─" * 80)
    lines.append(f"🟢 PASS: {n_pass}  🟡 BORDERLINE: {n_border}  🔴 FAIL: {n_fail}  (total: {total})")

    return "\n".join(lines)


def format_regime_profile(rows: List[dict], label: str) -> str:
    """
    Format _regime_profile.csv into a compact regime traffic-light block.
    Each of the 6 canonical regimes gets one line.
    """
    if not rows:
        return f"🗺 *{label}* — no regime data."

    # Build lookup by regime name
    regime_lookup: Dict[str, dict] = {}
    for r in rows:
        regime_lookup[str(r.get("regime", ""))] = r

    lines = [f"🗺 *{label}* — Regime Profile"]
    lines.append(f"{'Regime':<24} {'':>2} {'Status':<14} {'Conf':<7} {'MedPF':>6} {'MedExp':>8} {'MedRet%':>8} {'n':>5}")
    lines.append("─" * 80)

    for regime in REGIME_ORDER:
        r = regime_lookup.get(regime)
        if r is None:
            lines.append(f"⚪ {regime:<22}  MISSING")
            continue
        light = _light(r.get("status_light", "WHITE"))
        status = str(r.get("status", "?"))[:13]
        conf = str(r.get("confidence", "?"))[:6]
        med_pf = _fmt(r.get("median_pf"), ".2f")
        med_exp = _fmt(r.get("median_expectancy"), ".0f")
        med_ret = _fmt(r.get("median_return_pct"), ".1f") + "%"
        n = _fmt(r.get("median_regime_trades"), ".0f")
        comment = str(r.get("comment", "")).strip()
        comment_str = f"  # {comment}" if comment else ""
        lines.append(
            f"{light} {regime:<22}  {status:<13} {conf:<6} {med_pf:>6} {med_exp:>8} {med_ret:>8} {n:>5}{comment_str}"
        )

    return "\n".join(lines)


def send_results_for_step(chat_id: Optional[int], base_name: str, step_label: str) -> None:
    """
    Read the two most-recent result CSVs for this job and send formatted
    summaries to Telegram.  Called after each successful backtest step.
    """
    if not chat_id:
        return

    overall_path, regime_path = _find_latest_csvs(base_name)

    if not overall_path and not regime_path:
        send_telegram_text(chat_id, f"✅ {step_label} — backtest done, no result CSVs found yet.")
        return

    overall_rows = _read_csv_rows(overall_path)
    regime_rows = _read_csv_rows(regime_path)

    overall_text = format_overall_summary(overall_rows, step_label)
    regime_text = format_regime_profile(regime_rows, step_label)

    send_telegram_chunks(chat_id, overall_text)
    send_telegram_chunks(chat_id, regime_text)


# ---------------------------------------------------------------------------
# End results helpers
# ---------------------------------------------------------------------------


def generate_unique_blocks(
    prompt: str,
    temperature: float,
    *,
    existing_signatures: Optional[set] = None,
    uniqueness_label: str = "",
    max_attempts: int = 4,
    debug_label: str = "",
) -> LLMResult:
    duplicate_note = ""
    existing_signatures = existing_signatures or set()

    for attempt in range(1, max_attempts + 1):
        effective_prompt = prompt
        if uniqueness_label:
            effective_prompt += (
                "\n\nADDITIONAL REQUIREMENT:\n"
                f"- Variant label: {uniqueness_label}\n"
                "- Produce a materially different valid variant than prior variants.\n"
            )
        if duplicate_note:
            effective_prompt += "\n\n" + duplicate_note

        result = call_llm_blocks(
            effective_prompt,
            temperature=temperature,
            debug_label=debug_label,
        )
        sig = blocks_signature(result.blocks)
        if sig in existing_signatures:
            duplicate_note = (
                "Your previous answer duplicated an existing strategy variant. "
                "Return a materially different valid variant while keeping the task constraints."
            )
            logger.warning("Duplicate strategy variant detected for %s on attempt %s", uniqueness_label, attempt)
            continue
        return result

    raise ValueError(f"Failed to generate a unique valid strategy for {uniqueness_label or 'request'}")


def get_step_record(job_id: str, step_key: str) -> dict:
    rec = get_job_record(job_id)
    if not rec:
        raise KeyError(f"Job not found: {job_id}")
    step = rec.get("steps", {}).get(step_key)
    if not step:
        raise KeyError(f"Step not found: {job_id}/{step_key}")
    return step


def set_job_status(job_id: str, status: str, last_error: str = "") -> None:
    def _upd(rec: dict):
        rec["status"] = status
        rec["last_error"] = last_error

    update_job_record(job_id, _upd)


def set_step_status(job_id: str, step_key: str, status: str, *, error: str = "", summary: Optional[str] = None) -> None:
    now = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    def _upd(rec: dict):
        step = rec["steps"][step_key]
        step["status"] = status
        step["error"] = error or ""
        if summary is not None:
            step["summary"] = summary
        if status == "running":
            step["started_at"] = now
        if status in TERMINAL_STEP_STATUSES:
            step["finished_at"] = now

    update_job_record(job_id, _upd)


def save_generation_to_state(
    job_id: str,
    step_key: str,
    blocks: StrategyBlocks,
    signature: str,
    *,
    cache_key: Optional[str] = None,
) -> None:
    blocks_text = blocks.to_tagged_text()

    def _upd(rec: dict):
        step = rec["steps"][step_key]
        step["status"] = "generated"
        step["signature"] = signature

        seen = rec.setdefault("seen_signatures", [])
        if signature and signature not in seen:
            seen.append(signature)

        if step_key == "base":
            rec["base_blocks_text"] = blocks_text

        if cache_key:
            rec.setdefault("variant_blocks", {})[cache_key] = blocks_text

    update_job_record(job_id, _upd)


def cache_variant_blocks(job_id: str, cache_key: str, blocks: StrategyBlocks, signature: str) -> None:
    blocks_text = blocks.to_tagged_text()

    def _upd(rec: dict):
        rec.setdefault("variant_blocks", {})[cache_key] = blocks_text
        seen = rec.setdefault("seen_signatures", [])
        if signature and signature not in seen:
            seen.append(signature)
        if cache_key == "base":
            rec["base_blocks_text"] = blocks_text

    update_job_record(job_id, _upd)


def load_seen_signatures(job_id: str) -> set:
    rec = get_job_record(job_id) or {}
    return set(rec.get("seen_signatures", []))


def ensure_base_blocks_text(job_id: str) -> str:
    rec = get_job_record(job_id)
    if not rec:
        return ""

    base_blocks_text = rec.get("base_blocks_text", "")
    if base_blocks_text:
        return base_blocks_text

    base_step = rec.get("steps", {}).get("base", {})
    filename = base_step.get("filename", "")
    if filename:
        stem = Path(filename).stem
        blocks_path = LOG_DIR / f"{stem}.blocks.txt"
        if blocks_path.exists():
            content = blocks_path.read_text(encoding="utf-8").strip()

            def _upd(r: dict):
                r["base_blocks_text"] = content
                r.setdefault("variant_blocks", {})["base"] = content

            update_job_record(job_id, _upd)
            return content

    variant_blocks = rec.get("variant_blocks", {})
    if variant_blocks.get("base"):
        return variant_blocks["base"]

    return ""


def load_cached_variant_blocks_text(job_id: str, cache_key: str) -> str:
    rec = get_job_record(job_id) or {}
    return (rec.get("variant_blocks") or {}).get(cache_key, "")


def build_step_path(base_name: str, step_key: str) -> Path:
    filename = build_step_filename(base_name, step_key)
    return GENERATED_DIR / filename


def variant_cache_key_for_step(step_key: str) -> str:
    if step_key == "base":
        return "base"
    return step_key


def _debug_label_for_job_step(job: IdeaJob, step_key: str) -> str:
    filename = build_step_filename(job.base_name, step_key)
    if filename:
        return Path(filename).stem
    return f"{job.base_name}_{step_key}"


def _build_prompt_for_choice(
    prompt_key: str,
    base_blocks_text: str,
    choice_index: Optional[int],
    idea_text: str,
) -> str:
    if prompt_key == "base":
        return render_prompt(BASE_PROMPT, idea_text=idea_text)
    if prompt_key == "indicator_mutator":
        return render_prompt(
            IND_MUTATOR_PROMPT,
            base_blocks_text=base_blocks_text,
            choice_index=choice_index,
        )
    if prompt_key == "trigger_mutator":
        return render_prompt(
            TRIG_MUTATOR_PROMPT,
            base_blocks_text=base_blocks_text,
            choice_index=choice_index,
        )
    raise ValueError(f"Unknown prompt key: {prompt_key}")


def generate_blocks_for_meta(job: IdeaJob, meta: dict) -> Tuple[StrategyBlocks, str, str, str]:
    kind = meta["kind"]
    seen = load_seen_signatures(job.id)

    if kind == "base":
        prompt = _build_prompt_for_choice("base", "", None, job.idea_text)
        result = generate_unique_blocks(
            prompt,
            OPENROUTER_TEMPERATURE,
            existing_signatures=seen,
            uniqueness_label="base",
            debug_label=_debug_label_for_job_step(job, meta["key"]),
        )
        sig = blocks_signature(result.blocks)
        return result.blocks, sig, result.raw_text, prompt

    base_blocks_text = ensure_base_blocks_text(job.id)
    if not base_blocks_text:
        raise RuntimeError("Base blocks are unavailable; cannot continue mutator steps.")

    if kind == "solo_indicator":
        idx = meta["indicator_idx"]
        prompt = _build_prompt_for_choice("indicator_mutator", base_blocks_text, idx, job.idea_text)
        result = generate_unique_blocks(
            prompt,
            OPENROUTER_MUTATOR_TEMPERATURE,
            existing_signatures=seen,
            uniqueness_label=f"indicator-{idx:02d}",
            debug_label=_debug_label_for_job_step(job, meta["key"]),
        )
        sig = blocks_signature(result.blocks)
        return result.blocks, sig, result.raw_text, prompt

    if kind == "solo_trigger":
        idx = meta["trigger_idx"]
        prompt = _build_prompt_for_choice("trigger_mutator", base_blocks_text, idx, job.idea_text)
        result = generate_unique_blocks(
            prompt,
            OPENROUTER_MUTATOR_TEMPERATURE,
            existing_signatures=seen,
            uniqueness_label=f"trigger-{idx:02d}",
            debug_label=_debug_label_for_job_step(job, meta["key"]),
        )
        sig = blocks_signature(result.blocks)
        return result.blocks, sig, result.raw_text, prompt

    raise ValueError(f"Unsupported step kind: {kind}")


def generate_step_if_needed(job: IdeaJob, step_key: str) -> None:
    meta = STEP_META[step_key]
    step = get_step_record(job.id, step_key)
    status = step.get("status")
    path = build_step_path(job.base_name, step_key)

    if status in {"generated", "running", "success", "failed"} and path.exists():
        return

    send_telegram_text(job.chat_id, f"🧠 Generating {meta['label']}...")
    ensure_runtime_available_for_generated_scripts()

    blocks, sig, raw_text, prompt_used = generate_blocks_for_meta(job, meta)
    code = splice_into_template(blocks)
    compile(code, str(path), "exec")
    path.write_text(code, encoding="utf-8")

    save_generation_debug(path, prompt_used, raw_text, blocks)
    save_generation_to_state(
        job.id,
        step_key,
        blocks,
        sig,
        cache_key=variant_cache_key_for_step(step_key),
    )


def run_generated_step(job: IdeaJob, step_key: str) -> bool:
    meta = STEP_META[step_key]
    label = meta["label"]

    path = build_step_path(job.base_name, step_key)
    step = get_step_record(job.id, step_key)

    if step.get("status") == "success":
        return True
    if step.get("status") == "failed":
        return False
    if step.get("status") == "skipped":
        return False

    if not path.exists():
        set_step_status(job.id, step_key, "pending", error="Generated script missing; will regenerate.")
        generate_step_if_needed(job, step_key)
        if not path.exists():
            raise FileNotFoundError(f"Generated script still missing after regeneration: {path}")

    send_telegram_text(
        job.chat_id,
        f"▶️ Running {label}... Timeout={BACKTEST_TIMEOUT // 20} mins",
    )
    set_step_status(job.id, step_key, "running")

    rc, out, err = run_script_with_heartbeat(job, label, path)
    log_run(path, rc, out, err)

    if rc == 0:
        summary = extract_summary(out)
        set_step_status(job.id, step_key, "success", summary=summary, error="")
        # Send rich formatted results from CSVs
        send_results_for_step(job.chat_id, job.base_name, label)
        return True

    err_tail = "\n".join(err.strip().splitlines()[-25:])
    set_step_status(job.id, step_key, "failed", error=err_tail[:2000], summary="")
    send_telegram_text(job.chat_id, f"❌ {label} failed.\n{err_tail[:900]}")
    return False


def process_single_idea(job: IdeaJob) -> None:
    rec = get_job_record(job.id)
    if not rec:
        logger.error("Job %s missing from persistent state, skipping.", job.id)
        send_telegram_text(job.chat_id, f"Job {job.id} missing from state file and was skipped.")
        return

    if rec.get("status") in TERMINAL_JOB_STATUSES:
        logger.info("Job %s already terminal (%s), skipping.", job.id, rec.get("status"))
        return

    base_done = rec.get("steps", {}).get("base", {}).get("status") in TERMINAL_STEP_STATUSES
    intro = "Resuming" if base_done or rec.get("base_blocks_text") else "Starting"
    send_telegram_text(job.chat_id, f"{intro} job {job.id}\n{job.idea_text[:100]}")

    set_job_status(job.id, "running")

    try:
        for step_key in STEP_ORDER:
            meta = STEP_META[step_key]
            step = get_step_record(job.id, step_key)
            step_status = step.get("status")

            if step_status in TERMINAL_STEP_STATUSES:
                continue

            try:
                generate_step_if_needed(job, step_key)
                ok = run_generated_step(job, step_key)

                if step_key == "base" and not ok:
                    set_job_status(
                        job.id,
                        "aborted",
                        last_error=f"Base strategy failed. Check run_logs/{Path(get_step_record(job.id, 'base')['filename']).stem}.log",
                    )
                    send_telegram_text(job.chat_id, f"Job {job.id} aborted - base strategy failed to run.")
                    return

            except Exception as exc:
                err_text = f"{type(exc).__name__}: {exc}"
                logger.exception("Step %s failed on job %s: %s", step_key, job.id, exc)
                set_step_status(job.id, step_key, "failed", error=err_text)

                if step_key == "base":
                    set_job_status(job.id, "aborted", last_error=err_text)
                    send_telegram_text(job.chat_id, f"Job {job.id} aborted - base strategy crashed.\n{err_text}")
                    return

                send_telegram_text(job.chat_id, f"{meta['label']} crashed.\n{err_text}")

        final_rec = get_job_record(job.id)
        success_count, failure_count, skipped_count = count_job_outcomes(final_rec)
        set_job_status(job.id, "completed", last_error=final_rec.get("last_error", ""))

        # Final job summary
        send_telegram_text(
            job.chat_id,
            (
                f"✅ Job {job.id} complete.\n"
                f"Steps — 🟢 {success_count} passed  ❌ {failure_count} failed  ⏭ {skipped_count} skipped\n"
                f"Idea: {job.idea_text[:120]}"
            ),
        )

    except Exception as exc:
        err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        logger.exception("Job %s crashed: %s", job.id, exc)
        set_job_status(job.id, "queued", last_error=err)
        send_telegram_text(job.chat_id, f"Job {job.id} crashed.\n{err}")


def worker_loop() -> None:
    logger.info("Worker thread started and waiting for jobs.")
    print("Worker thread started and waiting for jobs.", flush=True)

    while True:
        job = job_queue.get()
        logger.info("Worker picked up job %s | %s", job.id, job.idea_text[:60])
        try:
            process_single_idea(job)
        except Exception as exc:
            logger.error("FATAL: Worker loop crashed on job %s: %s", job.id, exc)
            try:
                set_job_status(job.id, "queued", last_error=str(exc))
            except Exception:
                pass
            send_telegram_text(job.chat_id, f"FATAL worker error on job {job.id}: {exc}")
        finally:
            release_job_queue_slot(job.id)
            job_queue.task_done()


def build_status_message() -> str:
    state = read_state_copy()
    jobs = state.get("jobs", [])
    if not jobs:
        return "No jobs saved."

    lines = []
    resumable = 0
    for rec in jobs[-10:]:
        if rec.get("status") not in TERMINAL_JOB_STATUSES:
            resumable += 1

        step_bits = []
        for step_key in STEP_ORDER[:12]:
            step = rec.get("steps", {}).get(step_key, {})
            step_bits.append(f"{step_key}:{step.get('status', '?')}")
        if len(STEP_ORDER) > 12:
            step_bits.append(f"...+{len(STEP_ORDER) - 12} more")

        lines.append(
            f"{rec.get('id')} | {rec.get('status')} | {rec.get('idea_text', '')[:50]}\n"
            + ", ".join(step_bits)
        )

    header = (
        f"Saved jobs: {len(jobs)} | Resumable: {resumable}\n"
        f"Ind mutations: {len(INDICATOR_MUTATION_CHOICES)} | "
        f"Trig mutations: {len(TRIGGER_MUTATION_CHOICES)}"
    )
    return header + "\n\n" + "\n\n".join(lines)


async def continue_remaining_jobs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    count = enqueue_resumable_jobs()
    if count == 0:
        await update.message.reply_text("Nothing resumable found.")
    else:
        await update.message.reply_text(f"Queued {count} resumable jobs.")


async def handle_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(build_status_message()[:4000])


def make_new_job_from_text(text: str, chat_id: int) -> IdeaJob:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    short_slug = slugify(text)
    job_id = ts
    base_name = f"{ts}_{short_slug}"
    return IdeaJob(
        id=job_id,
        idea_text=text,
        source="telegram",
        chat_id=chat_id,
        base_name=base_name,
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_user or update.effective_user.id != TELEGRAM_ALLOWED_USER_ID:
        return
    if not update.message or not update.effective_chat:
        return

    text = (update.message.text or "").strip()
    if not text:
        return

    lowered = text.lower()
    if lowered == "continue":
        await continue_remaining_jobs(update, context)
        return
    if lowered == "status":
        await handle_status(update, context)
        return

    job = make_new_job_from_text(text, update.effective_chat.id)
    persist_new_job(job)
    queued = queue_job_if_needed(job)
    depth = job_queue.qsize()

    if queued:
        await update.message.reply_text(f"Queued job {job.id}. Queue depth: {depth}")
    else:
        await update.message.reply_text(f"Job {job.id} already queued/running.")


async def handle_continue_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_user or update.effective_user.id != TELEGRAM_ALLOWED_USER_ID:
        return
    if not update.message:
        return
    await continue_remaining_jobs(update, context)


async def handle_status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_user or update.effective_user.id != TELEGRAM_ALLOWED_USER_ID:
        return
    if not update.message:
        return
    await handle_status(update, context)


def main() -> None:
    ensure_state_file_exists()

    recovered_jobs, recovered_steps = recover_interrupted_jobs()
    if recovered_jobs or recovered_steps:
        logger.info(
            "Recovered %s interrupted jobs and %s interrupted steps.",
            recovered_jobs,
            recovered_steps,
        )

    worker_thread = threading.Thread(target=worker_loop, daemon=True)
    worker_thread.start()

    resumable_count = enqueue_resumable_jobs()
    if resumable_count:
        logger.info("Re-queued %s resumable jobs from previous session.", resumable_count)

    logger.info(
        "Execution plan: %s total steps (%s indicator mutations, %s trigger mutations)",
        len(EXECUTION_PLAN),
        len(INDICATOR_MUTATION_CHOICES),
        len(TRIGGER_MUTATION_CHOICES),
    )

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("continue", handle_continue_command))
    app.add_handler(CommandHandler("status", handle_status_command))
    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND & filters.User(TELEGRAM_ALLOWED_USER_ID),
            handle_text,
        )
    )

    logger.info("Bot polling started. Waiting for Telegram messages.")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()