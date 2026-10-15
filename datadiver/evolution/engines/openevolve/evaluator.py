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

"""OpenEvolve evaluator implementation for cognitive tasks."""

from concurrent import futures
import contextvars
import gc
import importlib
import inspect
import linecache
import math
import os
import sys
import threading
import typing
from typing import Any

from absl import flags
from absl import logging
from datadiver.evolution import constants
from datadiver.evolution import evolution_utils
from datadiver.library import code_metrics
from datadiver.library import dataset_utils
from datadiver.library import jax_model_fitting as dd_fitting
import numpy as np

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "0")

# Ensure absl flags are parsed before JAX operations are executed in workers.
# This prevents UnparsedFlagAccessError under spawned multiprocessing.
if not flags.FLAGS.is_parsed():
  flags.FLAGS(sys.argv[:1])

try:
  import chex  # pylint: disable=g-import-not-at-top
  import jax  # pylint: disable=g-import-not-at-top
  import jax.numpy as jnp  # pylint: disable=g-import-not-at-top

  jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
  jax.config.update("jax_enable_compilation_cache", False)
except (ImportError, RuntimeError):
  chex = None
  jax = None
  jnp = None

DEFAULT_MAX_RESTARTS = int(
    os.environ.get(
        "COGNITIVE_MAX_RESTARTS", str(constants.DEFAULT_MAX_RESTARTS)
    )
)
DEFAULT_N_CONVERGED_TO_BEST = int(
    os.environ.get(
        "COGNITIVE_N_CONVERGED_TO_BEST",
        str(constants.DEFAULT_N_CONVERGED_TO_BEST),
    )
)


_FITTING_WRAPPER_LOCK = threading.Lock()
_EVOLUTION_FITTING_ACTIVE: contextvars.ContextVar[bool] = (
    contextvars.ContextVar("dd_evolution_fitting_active", default=False)
)


def _install_fitting_wrapper() -> None:
  """Idempotently wraps `fit_choice_prediction_model` with scoped defaults."""
  with _FITTING_WRAPPER_LOCK:
    orig_fit = getattr(dd_fitting, "fit_choice_prediction_model", None)
    if orig_fit is None or getattr(orig_fit, "_dd_evolution_wrapped", False):
      return
    orig_sig = inspect.signature(orig_fit)

    def _wrapped_fit(*args: Any, **kwargs: Any) -> Any:
      if not _EVOLUTION_FITTING_ACTIVE.get():
        return orig_fit(*args, **kwargs)
      bound = orig_sig.bind_partial(*args, **kwargs)
      max_restarts = int(
          os.environ.get("COGNITIVE_MAX_RESTARTS", str(DEFAULT_MAX_RESTARTS))
      )
      n_converged = int(
          os.environ.get(
              "COGNITIVE_N_CONVERGED_TO_BEST", str(DEFAULT_N_CONVERGED_TO_BEST)
          )
      )
      if (
          "max_attempts_grad_descent" not in bound.arguments
          or bound.arguments["max_attempts_grad_descent"] > max_restarts
      ):
        bound.arguments["max_attempts_grad_descent"] = max_restarts
      if (
          "n_converged_to_best" not in bound.arguments
          or bound.arguments["n_converged_to_best"] > n_converged
      ):
        bound.arguments["n_converged_to_best"] = min(n_converged, max_restarts)
      bound.arguments.setdefault(
          "score_match_eps",
          float(
              os.environ.get(
                  "COGNITIVE_SCORE_MATCH_EPS",
                  str(constants.DEFAULT_SCORE_MATCH_EPS),
              )
          ),
      )
      bound.arguments.setdefault("fallback_behavior", "return_best")
      return orig_fit(*bound.args, **bound.kwargs)

    setattr(_wrapped_fit, "_dd_evolution_wrapped", True)
    dd_fitting.fit_choice_prediction_model = _wrapped_fit


_HARNESS_CACHE: dict[str, str] = {}
_EVOLVE_START_MARKER = "# EVOLVE-BLOCK-START"
_EVOLVE_END_MARKER = "# EVOLVE-BLOCK-END"


def _get_inputs(split: str | None = None) -> list[Any]:
  """Resolves dataset subject indices or split keys from environment variables.

  Args:
    split: Optional explicit split key override (e.g., 'odd' for held-out test).

  Returns:
    A list of inputs (either integer subject indices or split key strings).

  Raises:
    ValueError: If COGNITIVE_DATASET or COGNITIVE_DATASET_PATH is missing.
  """
  dataset_name = os.environ.get("COGNITIVE_DATASET", "example")
  if not dataset_name:
    raise ValueError("Missing COGNITIVE_DATASET environment variable.")

  effective_split = split or os.environ.get("COGNITIVE_SPLIT", "even")
  multisubject = os.environ.get("COGNITIVE_MULTISUBJECT") == "True"
  if multisubject:
    return [effective_split]

  raw_dataset_path = os.environ.get("COGNITIVE_DATASET_PATH", "").strip()
  if not raw_dataset_path:
    raise ValueError(
        "Missing COGNITIVE_DATASET_PATH environment variable. Set it to a"
        " standardized dataset JSON file."
    )
  n_inputs = dataset_utils.load_dataset_json(raw_dataset_path).n_subjects
  inputs: list[Any] = dataset_utils.get_indices_from_split(
      typing.cast(dataset_utils.SplitType, effective_split), n_inputs
  )

  max_subjects_env = os.environ.get(
      "COGNITIVE_MAX_SUBJECTS", constants.DEFAULT_MAX_SUBJECTS
  )
  if max_subjects_env and max_subjects_env.lower() != "all":
    try:
      max_subjects = int(max_subjects_env)
      if max_subjects > 0 and len(inputs) > max_subjects:
        logging.info(
            "[Evaluator] Subsampling inputs from %d to %d subjects (%s -> %s)",
            len(inputs),
            max_subjects,
            inputs,
            inputs[:max_subjects],
        )
        inputs = inputs[:max_subjects]
    except ValueError:
      pass
  return inputs


def parse_evolve_blocks(code: str) -> list[tuple[int, int, str]]:
  """Parses `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` blocks from code."""
  lines = code.replace("\r\n", "\n").split("\n")
  blocks: list[tuple[int, int, str]] = []
  in_block = False
  start_line = -1
  block_content: list[str] = []

  for line_idx, line in enumerate(lines):
    if _EVOLVE_START_MARKER in line:
      in_block = True
      start_line = line_idx
      block_content = []
    elif _EVOLVE_END_MARKER in line and in_block:
      in_block = False
      blocks.append((start_line, line_idx, "\n".join(block_content)))
    elif in_block:
      block_content.append(line)
  return blocks


def _split_evolve_code(code: str) -> tuple[str, str]:
  """Splits source code into `(evolve_block_code, non_evolve_harness_code)`."""
  normalized = code.replace("\r\n", "\n")
  blocks = parse_evolve_blocks(normalized)
  if blocks:
    lines = normalized.split("\n")
    excluded: set[int] = set()
    for start_line, end_line, _ in blocks:
      excluded.update(range(start_line, end_line + 1))
    evolve_part = "\n\n".join(block[2] for block in blocks).strip("\r\n") + "\n"
    harness_part = (
        "\n".join(
            line for idx, line in enumerate(lines) if idx not in excluded
        ).strip("\r\n")
        + "\n"
    )
    return evolve_part, harness_part
  if _EVOLVE_START_MARKER in normalized:
    before, after = normalized.split(_EVOLVE_START_MARKER, 1)
    if "\n" in after:
      after = after.split("\n", 1)[1]
    return after.strip("\r\n") + "\n", before.strip("\r\n") + "\n"
  return code, ""


def extract_evolve_block(code: str) -> str:
  """Extracts the mutable evolve block from source code if markers exist."""
  return _split_evolve_code(code)[0]


def extract_non_evolve_code(code: str) -> str:
  """Extracts the immutable harness code outside evolve block markers."""
  return _split_evolve_code(code)[1]


def _get_trusted_harness_code() -> str:
  """Loads and caches the non-evolve harness code from the task template."""
  explicit_path = os.environ.get("COGNITIVE_INITIAL_PROGRAM_PATH")
  if explicit_path and os.path.exists(explicit_path):
    template_path = explicit_path
  else:
    dataset_name = os.environ.get("COGNITIVE_DATASET", "example")
    prompt_name = os.environ.get("COGNITIVE_PROMPT", "comments")
    multisubject = os.environ.get("COGNITIVE_MULTISUBJECT") == "True"
    candidates = []
    if multisubject and not prompt_name.endswith("_multisubject"):
      candidates.append(f"{prompt_name}_multisubject.py")
    candidates.extend([
        f"{prompt_name}.py",
        "comments_multisubject.py",
        "comments.py",
    ])
    resolved_candidate = evolution_utils.resolve_task_template_path(
        dataset_name, candidates
    )
    template_path = (
        resolved_candidate if os.path.isfile(resolved_candidate) else ""
    )

  if not template_path:
    return ""

  if template_path not in _HARNESS_CACHE:
    with open(template_path, "r", encoding="utf-8") as template_file:
      _HARNESS_CACHE[template_path] = extract_non_evolve_code(
          template_file.read()
      )
  return _HARNESS_CACHE[template_path]


_EVAL_CACHE_COND = threading.Condition()
_active_evaluations = 0
_evals_since_cache_clear = 0
_MAX_EVALS_BEFORE_CACHE_CLEAR = 8


def _clear_jax_caches() -> None:
  """Clears JAX compilation caches and runs garbage collection."""
  if jax is not None:
    jax.clear_caches()
  gc.collect()


def evaluate_code(
    code: str,
    program_id: str = "candidate_program.py",
    optimization_mode: str | None = None,
    min_fitness: float | None = None,
    complexity_metric: str | None = None,
    server_target: str | None = None,
    split: str | None = None,
    timeout: float | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
  """Evaluates candidate model source code against dataset inputs.

  Args:
    code: Source code of candidate Python program.
    program_id: Label or filename identifier for logging and timing.
    optimization_mode: "fitness" or "complexity". If None, reads
      OPTIMIZATION_MODE env.
    min_fitness: Fitness threshold when mode is complexity. If None, reads
      MIN_FITNESS env.
    complexity_metric: Complexity metric name. If None, reads COMPLEXITY_METRIC
      env.
    server_target: Optional target address of an EvaluationServer. If specified,
      delegates execution to remote server via RPC.
    split: Optional dataset split override (e.g., "odd" for held-out test).
      Cannot be combined with `server_target`.
    timeout: Optional RPC timeout in seconds when `server_target` is set.

  Returns:
    A tuple of `(metrics, artifacts)`.

  Raises:
    ValueError: If both `server_target` and `split` are provided.
    AttributeError: If candidate code does not define `score_function` or
      `agent`.
  """
  if server_target:
    if split is not None:
      raise ValueError(
          "Cannot pass both server_target and split to evaluate_code: remote"
          " EvaluationServer uses its configured split."
      )
    try:
      eval_client_mod = importlib.import_module(
          "datadiver.evolution.evaluation_client"
      )
    except (ImportError, ModuleNotFoundError) as err:
      raise RuntimeError(
          "Remote evaluation via server_target requires"
          " datadiver.evolution.evaluation_client and gRPC dependencies."
      ) from err
    logging.info(
        "[Evaluator] Proxying evaluate_code for %s to server %s",
        program_id,
        server_target,
    )
    rpc_timeout = (
        timeout
        if timeout is not None
        else eval_client_mod.DEFAULT_RPC_TIMEOUT
    )
    return eval_client_mod.evaluate(
        target=server_target,
        program_code=code,
        program_id=program_id,
        optimization_mode=optimization_mode,
        min_fitness=min_fitness,
        complexity_metric=complexity_metric,
        timeout=rpc_timeout,
    )

  _install_fitting_wrapper()

  global _active_evaluations, _evals_since_cache_clear
  with _EVAL_CACHE_COND:
    while (
        _evals_since_cache_clear >= _MAX_EVALS_BEFORE_CACHE_CLEAR
        and _active_evaluations > 0
    ):
      _EVAL_CACHE_COND.wait()
    _active_evaluations += 1

  harness_namespace: dict[str, Any] = {}
  candidate_namespace: dict[str, Any] = {}
  filename = f"<evolved:{program_id}:{id(candidate_namespace)}>"
  fitting_token = _EVOLUTION_FITTING_ACTIVE.set(True)
  with evolution_utils.track_execution_time(
      label=program_id, warn_threshold_sec=30.0
  ):
    try:
      evolved_code = extract_evolve_block(code)
      logging.info(
          "[Evaluator] Starting evaluation of program: %s\n"
          "[Evaluator] Candidate Source Code:\n%s",
          program_id,
          evolved_code,
      )

      shared_globals: dict[str, Any] = {
          "Any": Any,
          "Dict": typing.Dict,
          "List": typing.List,
          "Optional": typing.Optional,
          "Tuple": typing.Tuple,
          "Union": typing.Union,
          "np": np,
      }
      if jax is not None:
        shared_globals["jax"] = jax
      if jnp is not None:
        shared_globals["jnp"] = jnp
      if chex is not None:
        shared_globals["chex"] = chex

      harness_namespace.update(shared_globals)
      candidate_namespace.update(shared_globals)

      harness_code = _get_trusted_harness_code()
      trusted_score_func = None
      if harness_code:
        exec(harness_code, harness_namespace)  # pylint: disable=exec-used
        trusted_score_func = harness_namespace.get("score_function")

      linecache.cache[filename] = (
          len(evolved_code),
          None,
          evolved_code.splitlines(True),
          filename,
      )
      exec(compile(evolved_code, filename, "exec"), candidate_namespace)  # pylint: disable=exec-used

      n_params_used = max(1, code_metrics.get_n_params_used(evolved_code))

      if trusted_score_func is not None:
        if "agent" not in candidate_namespace:
          raise AttributeError(
              "Candidate code must define 'agent' when a task harness is loaded"
          )
        harness_namespace["agent"] = candidate_namespace["agent"]
        score_func = trusted_score_func
      elif "score_function" in candidate_namespace:
        score_func = candidate_namespace["score_function"]
      else:
        raise AttributeError(
            "Candidate code does not contain 'score_function' or 'agent'"
        )

      inputs = _get_inputs(split=split)
      logging.info(
          "[Evaluator] Running score_function on %d subjects...", len(inputs)
      )

      def _eval_subject(subject_input: Any) -> float:
        try:
          raw_result: Any = score_func(subject_input)
          if isinstance(raw_result, dict):
            score_val = float(raw_result.get("score", 0.0))
          else:
            score_val = float(raw_result)
          if not math.isfinite(score_val):
            logging.warning(
                "[Evaluator] Subject %s returned non-finite score %s; using"
                " 0.0.",
                subject_input,
                score_val,
            )
            return 0.0
          return score_val
        except Exception as err:  # pylint: disable=broad-exception-caught
          logging.warning(
              "[Evaluator] Subject %s evaluation failed: %s",
              subject_input,
              err,
          )
          return 0.0

      max_workers = min(len(inputs), 16)
      if max_workers > 1:
        with futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
          eval_futures = [
              executor.submit(
                  contextvars.copy_context().run, _eval_subject, subject_input
              )
              for subject_input in inputs
          ]
          scores = [fut.result() for fut in eval_futures]
      else:
        scores = [_eval_subject(subject_input) for subject_input in inputs]

      fit_score = float(np.mean(scores)) if scores else 0.0
      if not math.isfinite(fit_score):
        fit_score = 0.0
      opt_mode = optimization_mode or os.environ.get(
          "OPTIMIZATION_MODE", constants.DEFAULT_OPTIMIZATION_MODE
      )
      metrics = compute_program_metrics(
          code=evolved_code,
          fit_score=fit_score,
          optimization_mode=opt_mode,
          min_fitness=min_fitness,
          complexity_metric=complexity_metric,
          n_params_used=n_params_used,
      )

      logging.info(
          "[Evaluator] Finished %s: opt_mode=%s, combined_score=%.4f"
          " (fit_score=%.4f, complexity=%.1f, subject scores: %s)",
          program_id,
          opt_mode,
          metrics["combined_score"],
          metrics["fit_score"],
          metrics["complexity"],
          [f"{score:.4f}" for score in scores],
      )
      return metrics, {}

    except Exception:
      logging.exception("[Evaluator] Failed evaluation for %s", program_id)
      raise
    finally:
      _EVOLUTION_FITTING_ACTIVE.reset(fitting_token)
      linecache.cache.pop(filename, None)
      harness_namespace.clear()
      candidate_namespace.clear()
      with _EVAL_CACHE_COND:
        _active_evaluations -= 1
        _evals_since_cache_clear += 1
        if _active_evaluations == 0:
          try:
            _clear_jax_caches()
            _evals_since_cache_clear = 0
          finally:
            _EVAL_CACHE_COND.notify_all()


def compute_program_metrics(
    code: str,
    fit_score: float,
    optimization_mode: str | None = None,
    min_fitness: float | None = None,
    complexity_metric: str | None = None,
    n_params_used: int | None = None,
) -> dict[str, float]:
  """Computes program metrics from code and fit_score for optimization_mode."""
  if not math.isfinite(fit_score):
    fit_score = 0.0
  evolved_code = extract_evolve_block(code)
  if n_params_used is None:
    n_params_used = max(1, code_metrics.get_n_params_used(evolved_code))

  metric = complexity_metric or os.environ.get(
      "COMPLEXITY_METRIC", constants.DEFAULT_COMPLEXITY_METRIC
  )

  raw_metric_name = metric
  for transform_name in code_metrics.TRANSFORM_FUNCTIONS:
    prefix = f"normalized_{transform_name}_"
    if raw_metric_name.startswith(prefix):
      raw_metric_name = raw_metric_name.removeprefix(prefix)
      break

  try:
    raw_metrics = code_metrics.get_complexity_metrics(evolved_code)
    complexity = float(raw_metrics[raw_metric_name])
  except Exception as err:  # pylint: disable=broad-exception-caught
    logging.warning("Failed to extract raw complexity metric: %s", err)
    complexity = float(len(evolved_code))

  opt_mode = optimization_mode or os.environ.get(
      "OPTIMIZATION_MODE", constants.DEFAULT_OPTIMIZATION_MODE
  )

  if opt_mode == "complexity":
    if min_fitness is not None:
      effective_min_fitness = min_fitness
    else:
      effective_min_fitness = float(
          os.environ.get("MIN_FITNESS", str(constants.DEFAULT_MIN_FITNESS))
      )
    if fit_score < effective_min_fitness:
      combined_score = fit_score
    else:
      try:
        scores_dict = code_metrics.get_complexity_scores(evolved_code)
        simplicity = float(scores_dict[f"{metric}_score"])
        if not math.isfinite(simplicity):
          simplicity = 0.0
      except Exception as err:  # pylint: disable=broad-exception-caught
        logging.warning(
            "Failed to compute complexity score: %s. Defaulting simplicity"
            " to 0.0.",
            err,
        )
        simplicity = 0.0
      combined_score = effective_min_fitness + simplicity
  else:
    combined_score = fit_score

  return {
      "combined_score": float(combined_score),
      "fit_score": float(fit_score),
      "complexity": float(complexity),
      "n_params": float(n_params_used),
  }


def evaluate(program_path: str) -> dict[str, float]:
  """Evaluates a candidate cognitive model program against dataset inputs.

  Dynamically loaded and executed by OpenEvolve. Delegates both local and
  remote RPC evaluation through `evaluate_code`.

  Args:
    program_path: Absolute path to the candidate Python file to evaluate.

  Returns:
    A dictionary containing the evaluation metrics (including 'combined_score').
  """
  filename = os.path.basename(program_path)
  with open(program_path, "r", encoding="utf-8") as program_file:
    code = program_file.read()

  server_target = os.environ.get("EVALUATION_SERVER_TARGET") or os.environ.get(
      "EVALUATOR_BNS"
  )
  env_min_fitness = os.environ.get("MIN_FITNESS")
  eval_timeout = float(
      os.environ.get(
          "EVALUATION_RPC_TIMEOUT", str(constants.DEFAULT_EVALUATION_TIMEOUT)
      )
  )
  metrics, _ = evaluate_code(
      code=code,
      program_id=filename,
      optimization_mode=os.environ.get("OPTIMIZATION_MODE"),
      min_fitness=(
          float(env_min_fitness) if env_min_fitness is not None else None
      ),
      complexity_metric=os.environ.get("COMPLEXITY_METRIC"),
      server_target=server_target,
      timeout=eval_timeout,
  )
  return metrics
