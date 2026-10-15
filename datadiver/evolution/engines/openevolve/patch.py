# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AST patching, syntax healing, and runtime enhancements for OpenEvolve."""

import ast
from collections.abc import Callable
import importlib
import logging
import os
import re
from typing import Any

from datadiver.evolution import evolution_utils

logger = logging.getLogger(__name__)

_ANY_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\r?\n(.*?)```", re.DOTALL)
_UNCLOSED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\r?\n(.*)$", re.DOTALL)
_LEADING_FENCE_RE = re.compile(r"^\s*```(?:[a-zA-Z0-9_+-]+)?\r?\n?")
_TRAILING_FENCE_RE = re.compile(r"\r?\n?```+\s*$")
_DEFAULT_DIFF_PATTERN = (
    r"<<<<<<< SEARCH\r?\n(.*?)=======\r?\n(.*?)>>>>>>> REPLACE"
)
_SENTINEL_UNSET = object()
_artifacts_module_cache: Any = _SENTINEL_UNSET


def _get_artifacts_module() -> Any:
  """Lazily imports and caches `datadiver.evolution.artifacts`, or None."""
  global _artifacts_module_cache
  if _artifacts_module_cache is _SENTINEL_UNSET:
    try:
      _artifacts_module_cache = importlib.import_module(
          "datadiver.evolution.artifacts"
      )
    except (ImportError, ModuleNotFoundError):
      _artifacts_module_cache = None
  return _artifacts_module_cache


def heal_truncated_python_code(code: str) -> str:
  """Heals truncated Python code by closing open quotes and trimming bad lines.

  Checks `trim_count = 0` first (original code and unclosed triple-quote repair)
  before trimming up to 14 trailing lines until `ast.parse` succeeds.

  Args:
    code: Source code string potentially truncated.

  Returns:
    Syntactically valid Python code if repair succeeds, or original code.
  """
  if not code.strip():
    return code

  lines = code.splitlines()
  max_trim = min(15, len(lines))
  for trim_count in range(max_trim):
    trimmed = code if trim_count == 0 else "\n".join(lines[:-trim_count])
    if not trimmed.strip():
      break
    for suffix in ("", '\n"""\n', "\n'''\n"):
      if (
          trim_count == 0
          and suffix
          and trimmed.count(suffix.strip()) % 2 == 0
      ):
        continue
      candidate = trimmed + suffix
      try:
        ast.parse(candidate)
        if trim_count > 0 or suffix:
          logger.info(
              "Healed truncated Python code by trimming %d trailing lines and"
              " suffix: %r",
              trim_count,
              suffix,
          )
        return candidate
      except SyntaxError:
        continue

  return code


def robust_parse_full_rewrite(
    llm_response: str, language: str = "python"
) -> str | None:
  """Extracts code rewrites robustly supporting CRLF, truncation, and stripping.

  Args:
    llm_response: Raw text response from LLM containing markdown code blocks.
    language: Target programming language identifier (defaults to 'python').

  Returns:
    Extracted and healed code string, or None if no code could be extracted.
  """
  if not llm_response:
    return None

  patterns: list[re.Pattern[str]] = []
  if isinstance(language, str) and language:
    patterns.append(
        re.compile(
            r"```" + re.escape(language) + r"\r?\n(.*?)```", re.DOTALL
        )
    )
  patterns.extend((_ANY_BLOCK_RE, _UNCLOSED_BLOCK_RE))

  is_python = not language or (
      isinstance(language, str)
      and language.strip().lower() in ("python", "py", "python3")
  )

  for pattern in patterns:
    match = pattern.search(llm_response)
    if match:
      extracted = _TRAILING_FENCE_RE.sub("", match.group(1).strip()).strip()
      return heal_truncated_python_code(extracted) if is_python else extracted

  cleaned = _LEADING_FENCE_RE.sub("", llm_response)
  cleaned = _TRAILING_FENCE_RE.sub("", cleaned).strip()
  return heal_truncated_python_code(cleaned) if is_python else cleaned


def robust_extract_diffs(
    diff_text: str,
    diff_pattern: str = _DEFAULT_DIFF_PATTERN,
) -> list[tuple[str, str]]:
  """Extracts search/replace diff blocks supporting both LF and CRLF endings.

  Args:
    diff_text: Raw diff text containing SEARCH/REPLACE blocks.
    diff_pattern: Regex pattern matching SEARCH/REPLACE blocks.

  Returns:
    List of tuples of `(search_block, replace_block)`.
  """
  normalized_text = diff_text.replace("\r\n", "\n").replace("\r", "\n")
  blocks = re.findall(diff_pattern, normalized_text, re.DOTALL)
  return [(search.rstrip(), replace.rstrip()) for search, replace in blocks]


def _program_fit_score(program: Any) -> float:
  """Returns numeric fit score for a program, falling back to combined_score."""
  metrics = getattr(program, "metrics", None) or {}
  score = metrics.get("fit_score")
  if score is None:
    score = metrics.get("combined_score")
  return float(score) if score is not None else 0.0


def _should_discard_candidate(
    db: Any, program: Any, iteration: int
) -> bool:
  """Returns True when a non-seed candidate fails error or floor checks."""
  metrics = getattr(program, "metrics", None) or {}
  fit_score = _program_fit_score(program)
  has_error = bool(metrics.get("error")) or (
      "stage1_passed" in metrics and metrics["stage1_passed"] == 0.0
  )
  programs_dict = getattr(db, "programs", {})

  if (has_error or fit_score <= 0.0) and any(
      _program_fit_score(existing) > 0.0 for existing in programs_dict.values()
  ):
    logger.debug(
        "Discarding candidate %s (iter %d): fit_score=%.4f, error=%s",
        getattr(program, "id", "unknown"),
        iteration,
        fit_score,
        metrics.get("error"),
    )
    return True

  if (
      os.environ.get("OPTIMIZATION_MODE") == "complexity"
      and "MIN_FITNESS" in os.environ
  ):
    try:
      min_fit = float(os.environ["MIN_FITNESS"])
    except ValueError:
      return False
    if fit_score < min_fit and any(
        _program_fit_score(existing) >= min_fit
        for existing in programs_dict.values()
    ):
      logger.debug(
          "Discarding Stage 2 candidate %s (iter %d): fit_score %.4f <"
          " min_fitness %.4f",
          getattr(program, "id", "unknown"),
          iteration,
          fit_score,
          min_fit,
      )
      return True
  return False


def patched_db_add(
    self: Any,
    program: Any,
    iteration: int | None = None,
    target_island: int | None = None,
    orig_fn: Any = None,
) -> str | None:
  """Filters out failed or sub-threshold programs before adding to database.

  Args:
    self: ProgramDatabase instance.
    program: Program candidate object.
    iteration: Evolution iteration index.
    target_island: Optional island index for MAP-Elites islands.
    orig_fn: Original ProgramDatabase.add function.

  Returns:
    Program ID string, or None if discarded or rejected by the database.
  """
  if iteration is not None:
    program.iteration_found = iteration
    self.last_iteration = max(getattr(self, "last_iteration", 0), iteration)

  if iteration is not None and iteration > 0:
    if _should_discard_candidate(self, program, iteration):
      return None

  if orig_fn is not None:
    if iteration is not None:
      added_id = orig_fn(
          self, program, iteration=iteration, target_island=target_island
      )
    else:
      added_id = orig_fn(self, program, target_island=target_island)
  else:
    added_id = getattr(program, "id", "prog")
    if hasattr(self, "programs") and isinstance(self.programs, dict):
      self.programs[added_id] = program

  if added_id is None:
    return None

  traj_dir = os.environ.get("EVOLUTION_TRAJECTORY_DIR")
  gen = int(getattr(program, "generation", 0) or 0)
  meta = getattr(program, "metadata", None) or {}
  is_migration_copy = bool(meta.get("migrant")) or (
      iteration is None and target_island is not None and gen > 0
  )
  if traj_dir and not is_migration_copy:
    eff_iter = int(
        iteration
        if iteration is not None
        else getattr(program, "iteration_found", 0) or 0
    )
    prog_id = str(getattr(program, "id", added_id))
    metrics = getattr(program, "metrics", None) or {}
    parent_id = getattr(program, "parent_id", None)
    code = str(getattr(program, "code", "") or "")
    if eff_iter == 0 and gen == 0 and parent_id is None:
      try:
        evolution_utils.write_initial_program_info(
            traj_dir,
            program_id=prog_id,
            metrics=metrics,
            code=code,
            language=getattr(program, "language", "python"),
        )
      except (OSError, TypeError, ValueError) as err:
        logger.debug("Failed saving initial program info: %s", err)

    artifacts_module = _get_artifacts_module()
    if artifacts_module is not None and hasattr(
        artifacts_module, "append_trajectory_record"
    ):
      try:
        artifacts_module.append_trajectory_record(
            traj_dir,
            iteration=eff_iter,
            program_id=prog_id,
            metrics=metrics,
            parent_id=parent_id,
            generation=gen,
            code=code,
        )
      except Exception as err:  # pylint: disable=broad-exception-caught
        logger.debug("Failed recording trajectory entry: %s", err)

  return added_id


def _patch_attr(
    module_name: str,
    cls_name: str | None,
    attr_name: str,
    make_wrapper: Callable[[Any], Any],
) -> bool:
  """Idempotently monkey-patches `attr_name` on a module or class."""
  try:
    mod = importlib.import_module(module_name)
  except (ImportError, ModuleNotFoundError):
    return False
  target = mod if cls_name is None else getattr(mod, cls_name, None)
  if target is None:
    return False
  current = getattr(target, attr_name, None)
  if getattr(current, "_dd_patched", False):
    return True
  wrapped = make_wrapper(current)
  setattr(wrapped, "_dd_patched", True)
  setattr(target, attr_name, wrapped)
  return True


def _make_db_add_wrapper(orig_add: Any) -> Callable[..., str | None]:
  """Builds the `ProgramDatabase.add` wrapper around `orig_add`."""

  def _db_add(
      self: Any,
      program: Any,
      iteration: int | None = None,
      target_island: int | None = None,
  ) -> str | None:
    return patched_db_add(
        self,
        program,
        iteration=iteration,
        target_island=target_island,
        orig_fn=orig_add,
    )

  return _db_add


def _make_shutdown_wrapper(orig_req_shutdown: Any) -> Callable[[Any], None]:
  """Builds the `ProcessParallelController.request_shutdown` wrapper."""

  def _req_shutdown(self: Any) -> None:
    if hasattr(self, "database"):
      self.database.shutdown_requested = True
    if orig_req_shutdown is not None:
      orig_req_shutdown(self)

  return _req_shutdown


def apply_patches() -> bool:
  """Idempotently applies monkey patches to OpenEvolve classes when installed.

  Returns:
    True if any patches are active on OpenEvolve, False otherwise.
  """
  results = [
      _patch_attr(
          "openevolve.utils.code_utils",
          None,
          "parse_full_rewrite",
          lambda _: robust_parse_full_rewrite,
      ),
      _patch_attr(
          "openevolve.utils.code_utils",
          None,
          "extract_diffs",
          lambda _: robust_extract_diffs,
      ),
      _patch_attr(
          "openevolve.database",
          "ProgramDatabase",
          "add",
          _make_db_add_wrapper,
      ),
      _patch_attr(
          "openevolve.process_parallel",
          "ProcessParallelController",
          "request_shutdown",
          _make_shutdown_wrapper,
      ),
  ]
  return any(results)


apply_patches()
