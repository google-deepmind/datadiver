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

"""Evolution runner using OpenEvolve engine."""

import asyncio
from collections.abc import Mapping
import copy
import importlib
import json
import multiprocessing
import os
import tempfile
import types
from typing import Any

from absl import logging
from datadiver.evolution import constants
from datadiver.evolution import evolution_utils
from datadiver.evolution import prompt_parser
from datadiver.evolution import runners_lib
from datadiver.evolution.engines.openevolve import evaluator
from datadiver.evolution.engines.openevolve import patch
import yaml

patch.apply_patches()

try:
  multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
  pass

try:
  oe_config = importlib.import_module("openevolve.config")
  oe_controller = importlib.import_module("openevolve.controller")
except (ImportError, ModuleNotFoundError):
  oe_config = None
  oe_controller = None

# Preset overrides applied on top of configs/default_config.yaml.
CONFIG_PRESETS: Mapping[str, Mapping[str, Any]] = types.MappingProxyType({
    "borg": types.MappingProxyType({
        "max_iterations": 100,
        "log_level": "DEBUG",
        "evaluator": types.MappingProxyType({
            "parallel_evaluations": 32,
        }),
    }),
})

DIFF_USER_TEMPLATE = (
    "## Prior programs\n"
    "Previously we found that the following programs performed well on the task"
    " at hand, though we believe that it is still possible to do better:\n\n"
    "{{evolution_history}}\n\n"
    "## Current program\n"
    "Here is the current program you are trying to improve (you will need to"
    " propose\n"
    "a modification to it below):\n\n"
    "Average score: {{fitness_score}}\n"
    "```{{language}}\n"
    "{{current_program}}\n"
    "```\n\n"
    "## *SEARCH/REPLACE block* Rules:\n\n"
    "{search_replace_rules}\n\n"
    "## Task\n"
    "{{task_instruction}} {{focus_sentence}}\n"
    "{{trigger_chain_of_thought}}Describe each change with a *SEARCH/REPLACE"
    " block*.\n"
)

FULL_REWRITE_USER_TEMPLATE = (
    "## Prior programs\n"
    "Previously we found that the following programs performed well on the task"
    " at hand, though we believe that it is still possible to do better:\n\n"
    "{evolution_history}\n\n"
    "## Current program\n"
    "Here is the current program you are trying to improve (you will need to"
    " propose\n"
    "a modification to it below):\n\n"
    "Average score: {fitness_score}\n"
    "```{language}\n"
    "{current_program}\n"
    "```\n\n"
    "## Task\n"
    "{task_instruction} {focus_sentence}\n"
    "Rewrite the program or `agent` function {rewrite_goal}\n"
    "Provide the complete updated code within ```python ... ``` fences.\n"
    "Make sure all computations are compatible with JAX tracing.\n\n"
    "{trigger_chain_of_thought}\n"
)


def _deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> None:
  """Recursively merges nested `overrides` mappings into `base` in place."""
  for key, value in overrides.items():
    if isinstance(value, Mapping) and isinstance(base.get(key), dict):
      _deep_merge(base[key], value)
    elif isinstance(value, Mapping):
      nested: dict[str, Any] = {}
      _deep_merge(nested, value)
      base[key] = nested
    else:
      base[key] = copy.deepcopy(value)


def load_config_dict(config_path: str | None = None) -> dict[str, Any]:
  """Loads the OpenEvolve YAML config dictionary with optional preset overrides.

  Args:
    config_path: Preset label (such as `'borg'`), path to a custom YAML file,
      or None/empty for the bundled `default_config.yaml`.

  Returns:
    Mutable configuration dictionary ready for override application.
  """
  configs_dir = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "configs"
  )
  default_yaml = os.path.join(configs_dir, "default_config.yaml")
  if not config_path or config_path in CONFIG_PRESETS:
    yaml_path = default_yaml
  else:
    yaml_path = config_path

  logging.info("Loading OpenEvolve config from %s", yaml_path)
  with open(yaml_path, "r", encoding="utf-8") as yaml_file:
    cfg_dict: dict[str, Any] = yaml.safe_load(yaml_file) or {}

  if config_path and config_path in CONFIG_PRESETS:
    _deep_merge(cfg_dict, CONFIG_PRESETS[config_path])
  return cfg_dict


def _persist_initial_program(
    controller_output_dir: str, programs: Mapping[Any, Any]
) -> None:
  """Writes `initial_program_info.json` from live DB or `trajectory.jsonl`."""
  initial_programs = [
      prog
      for prog in programs.values()
      if (
          getattr(prog, "iteration_found", None) == 0
          or getattr(prog, "parent_id", None) is None
      )
      and int(getattr(prog, "generation", 0) or 0) == 0
      and not (getattr(prog, "metadata", None) or {}).get("migrant")
  ]
  if initial_programs:
    init_prog = initial_programs[0]
    try:
      evolution_utils.write_initial_program_info(
          controller_output_dir,
          program_id=str(init_prog.id),
          metrics=init_prog.metrics,
          code=str(getattr(init_prog, "code", "") or ""),
          language=getattr(init_prog, "language", "python"),
          overwrite=True,
      )
    except (OSError, TypeError, ValueError) as err:
      logging.warning("Failed saving initial program info: %s", err)
    return

  initial_info_path = os.path.join(
      controller_output_dir, "initial", "initial_program_info.json"
  )
  traj_path = os.path.join(controller_output_dir, "trajectory.jsonl")
  if os.path.exists(initial_info_path) or not os.path.exists(traj_path):
    return

  try:
    with open(traj_path, "r", encoding="utf-8") as traj_file:
      for line in traj_file:
        if not line.strip():
          continue
        row = json.loads(line)
        if (
            int(row.get("iteration", -1)) == 0
            and int(row.get("generation", 0) or 0) == 0
        ):
          evolution_utils.write_initial_program_info(
              controller_output_dir,
              program_id=str(row.get("id", "iter_0")),
              metrics=row.get("metrics", {}),
              code=str(row.get("code", "") or ""),
              overwrite=True,
          )
          logging.info(
              "Recovered initial program info from trajectory.jsonl to %s",
              initial_info_path,
          )
          return
  except (OSError, json.JSONDecodeError, ValueError) as err:
    logging.warning(
        "Failed recovering initial program info from trajectory.jsonl: %s",
        err,
    )


class OpenEvolveRunner(runners_lib.EvolutionRunner):
  """Evolution runner using OpenEvolve engine."""

  @classmethod
  def find_latest_local_checkpoint(
      cls, checkpoints_dir: str
  ) -> tuple[str | None, int | None]:
    """Finds the newest valid local checkpoint directory and its iteration."""
    if not os.path.isdir(checkpoints_dir):
      return None, None

    candidates: list[tuple[int, str]] = []
    try:
      entries = os.listdir(checkpoints_dir)
    except OSError:
      return None, None

    for entry in entries:
      if not entry.startswith("checkpoint_"):
        continue
      try:
        ckpt_num = int(entry.split("_", 1)[1])
      except (ValueError, IndexError):
        continue
      candidates.append((ckpt_num, os.path.join(checkpoints_dir, entry)))

    for ckpt_num, ckpt_path in sorted(candidates, reverse=True):
      metadata_path = os.path.join(ckpt_path, "metadata.json")
      programs_dir = os.path.join(ckpt_path, "programs")
      if os.path.isfile(metadata_path) and os.path.isdir(programs_dir):
        try:
          if any(name.endswith(".json") for name in os.listdir(programs_dir)):
            return ckpt_path, ckpt_num
        except OSError:
          continue
    return None, None

  def run(
      self,
      config: runners_lib.RunnerConfig,
      output_dir: str,
  ) -> dict[str, Any]:
    """Runs the OpenEvolve evolution loop.

    Args:
      config: Runner configuration (`RunnerConfig`).
      output_dir: Directory to save results and checkpoints.

    Returns:
      A dictionary containing evolution results (`train_score`, `best_code`,
      `all_programs`).

    Raises:
      RuntimeError: If OpenEvolve is not available in the runtime.
      InterruptedError: If the evolution run is interrupted by a shutdown
        signal.
    """
    if oe_controller is None or oe_config is None:
      raise RuntimeError(
          "OpenEvolve is not installed or available in the current environment."
      )

    initial_program_path = self._get_initial_program_path(config)
    env_updates = {
        "COGNITIVE_DATASET": config.dataset,
        "COGNITIVE_SPLIT": config.split,
        "COGNITIVE_MULTISUBJECT": str(config.multisubject),
        "COGNITIVE_PROMPT": config.prompt,
        "COGNITIVE_INITIAL_PROGRAM_PATH": initial_program_path,
        "OPTIMIZATION_MODE": str(config.optimization_mode),
        "MIN_FITNESS": str(config.min_fitness),
        "COMPLEXITY_METRIC": str(config.complexity_metric),
        "COGNITIVE_MAX_SUBJECTS": str(
            config.max_subjects
            if config.max_subjects is not None
            else constants.DEFAULT_MAX_SUBJECTS
        ),
        "COGNITIVE_MAX_RESTARTS": str(
            config.max_restarts
            if config.max_restarts is not None
            else constants.DEFAULT_MAX_RESTARTS
        ),
        "COGNITIVE_N_CONVERGED_TO_BEST": str(
            config.n_converged_to_best
            if config.n_converged_to_best is not None
            else constants.DEFAULT_N_CONVERGED_TO_BEST
        ),
    }
    if config.dataset_path:
      env_updates["COGNITIVE_DATASET_PATH"] = str(config.dataset_path)
    if config.evaluation_server_target:
      env_updates["EVALUATION_SERVER_TARGET"] = str(
          config.evaluation_server_target
      )
    os.environ.update(env_updates)

    evaluator_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "evaluator.py"
    )
    controller_config = self.get_controller_config(config)
    temp_prompt_dir = self._prepare_prompt_template(controller_config, config)

    with temp_prompt_dir:
      controller_config.prompt.template_dir = temp_prompt_dir.name
      logging.info("Configured prompt in temp folder: %s", temp_prompt_dir.name)

      with open(initial_program_path, "r", encoding="utf-8") as init_file:
        extracted_initial_code = evaluator.extract_evolve_block(
            init_file.read()
        )
      extracted_program_path = os.path.join(
          temp_prompt_dir.name,
          f"initial_{os.path.basename(initial_program_path)}",
      )
      with open(extracted_program_path, "w", encoding="utf-8") as ext_file:
        ext_file.write(extracted_initial_code)

      task_label = f"{config.dataset}_{config.prompt}"
      if config.multisubject:
        task_label += "_multisubject"

      controller_output_dir = os.path.join(output_dir, task_label)
      os.makedirs(controller_output_dir, exist_ok=True)
      os.environ["EVOLUTION_TRAJECTORY_DIR"] = controller_output_dir

      controller = oe_controller.OpenEvolve(
          initial_program_path=extracted_program_path,
          evaluation_file=evaluator_path,
          config=controller_config,
          output_dir=controller_output_dir,
      )

      existing_ckpt_path, existing_ckpt_iter = (
          self.find_latest_local_checkpoint(
              os.path.join(controller_output_dir, "checkpoints")
          )
      )
      resume_checkpoint_path = config.checkpoint_path
      run_iterations: int | None = None
      if existing_ckpt_path is not None and existing_ckpt_iter is not None:
        resume_checkpoint_path = existing_ckpt_path
        if (
            controller_config.max_iterations is not None
            and existing_ckpt_iter > 0
        ):
          run_iterations = max(
              0, controller_config.max_iterations - existing_ckpt_iter
          )
        logging.info(
            "Resuming from existing checkpoint in output_dir: %s"
            " (last_iteration=%d, remaining_iterations=%s)",
            resume_checkpoint_path,
            existing_ckpt_iter,
            run_iterations,
        )

      run_kwargs: dict[str, Any] = {"checkpoint_path": resume_checkpoint_path}
      if run_iterations is not None:
        run_kwargs["iterations"] = run_iterations

      logging.info("Starting OpenEvolve controller...")
      if run_iterations == 0 and resume_checkpoint_path is not None:
        logging.info(
            "Existing checkpoint at iteration %d already reached"
            " max_iterations=%s; loading checkpoint directly.",
            existing_ckpt_iter,
            controller_config.max_iterations,
        )
        controller._load_checkpoint(resume_checkpoint_path)  # pylint: disable=protected-access
        best_program = controller.database.get_best_program()
      else:
        try:
          asyncio.get_running_loop()
        except RuntimeError:
          best_program = asyncio.run(controller.run(**run_kwargs))
        else:
          raise RuntimeError(
              "OpenEvolveRunner.run() cannot be called from a running asyncio"
              " event loop; call it from a synchronous context."
          )

    logging.info("Cleaned up temporary templates folder.")

    train_score = None
    if best_program:
      train_score = best_program.metrics.get("combined_score")
      logging.info("Evolution finished. Best program score: %s", train_score)
    else:
      logging.warning("Evolution finished but no valid program was evolved.")

    last_iter = getattr(controller.database, "last_iteration", 0)
    if last_iter >= 0 and getattr(controller.database, "programs", None):
      logging.info("Saving final checkpoint at iteration %d", last_iter)
      controller._save_checkpoint(last_iter)  # pylint: disable=protected-access

    shutdown_req = getattr(controller.database, "shutdown_requested", False)
    if isinstance(shutdown_req, bool) and shutdown_req:
      logging.warning(
          "OpenEvolve run was interrupted by a shutdown signal at iteration %d;"
          " skipping evolution_complete.json marker.",
          last_iter,
      )
      raise InterruptedError(
          "OpenEvolve run interrupted by shutdown signal at iteration"
          f" {last_iter}"
      )

    _persist_initial_program(
        controller_output_dir, controller.database.programs
    )

    complete_path = os.path.join(
        controller_output_dir, "evolution_complete.json"
    )
    try:
      with open(complete_path, "w", encoding="utf-8") as complete_file:
        json.dump(
            {
                "completed": True,
                "engine": "openevolve",
                "task": config.task,
                "last_iteration": last_iter,
                "train_score": train_score,
            },
            complete_file,
            indent=2,
        )
      logging.info("Saved evolution complete marker to %s", complete_path)
    except OSError as err:
      logging.warning("Failed saving evolution complete marker: %s", err)

    return {
        "train_score": train_score,
        "best_code": best_program.code if best_program else None,
        "all_programs": [
            {"code": prog.code, "metrics": prog.metrics}
            for prog in controller.database.programs.values()
        ],
    }

  @staticmethod
  def _get_initial_program_path(config: runners_lib.RunnerConfig) -> str:
    """Resolves the initial program template path."""
    if config.initial_program_path:
      return config.initial_program_path
    return evolution_utils.resolve_task_template_path(config.task)

  @staticmethod
  def get_controller_config(
      config: runners_lib.RunnerConfig,
  ) -> Any:
    """Resolves, applies overrides to, and loads OpenEvolve configuration."""
    cfg_dict = load_config_dict(config.config_path)

    if config.api_key is not None:
      cfg_dict.setdefault("llm", {})["api_key"] = config.api_key
    if config.random_seed is not None:
      cfg_dict["random_seed"] = config.random_seed
      cfg_dict.setdefault("database", {})["random_seed"] = config.random_seed
    if config.max_iterations is not None:
      cfg_dict["max_iterations"] = config.max_iterations
    if config.checkpoint_interval is not None:
      cfg_dict["checkpoint_interval"] = config.checkpoint_interval
    elif config.max_iterations is not None:
      cfg_dict["checkpoint_interval"] = max(1, config.max_iterations // 10)

    parallel_evals_env = os.environ.get("OPENEVOLVE_PARALLEL_EVALUATIONS")
    if parallel_evals_env:
      try:
        parallel_evals = int(parallel_evals_env)
        if parallel_evals > 0:
          cfg_dict.setdefault("evaluator", {})[
              "parallel_evaluations"
          ] = parallel_evals
      except ValueError:
        pass

    if oe_config is not None:
      controller_config = oe_config.Config.from_dict(cfg_dict)
      controller_config.llm.update_model_params(
          {"system_message": controller_config.prompt.system_message}
      )
      return controller_config
    return cfg_dict

  @staticmethod
  def _prepare_prompt_template(
      controller_config: Any,
      config: runners_lib.RunnerConfig | None = None,
  ) -> tempfile.TemporaryDirectory[str]:
    """Parses prompt configs and writes templates and variations to temp dir."""
    prompt_dir = os.path.abspath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "data",
            "prompts",
        )
    )
    is_complexity = (
        config is not None
        and getattr(config, "optimization_mode", None) == "complexity"
    )

    if config is not None and config.prompt_config_path:
      prompt_config_path = config.prompt_config_path
    else:
      filename = (
          "complexity_prompt_config.json"
          if is_complexity
          else "fitness_prompt_config.json"
      )
      prompt_config_path = os.path.join(prompt_dir, filename)

    prompt_md_path = config.prompt_md_path if config is not None else None
    logging.info("Loading unified prompt from %s", prompt_config_path)
    prompt_sections, variations = prompt_parser.load_prompt(
        prompt_config_path=prompt_config_path,
        prompt_md_path=prompt_md_path,
    )

    temp_prompt_dir = tempfile.TemporaryDirectory()
    rewrite_goal = (
        "to simplify its implementation."
        if is_complexity
        else "to improve performance."
    )
    template_files = {
        "system_message.txt": (
            f"{prompt_sections['persona']}\n\n"
            "# Context\n\n## Program structure\n"
            f"{prompt_sections['program_structure']}"
        ),
        "evolution_history.txt": "{top_programs}\n",
        "top_program.txt": (
            "Average score: {score}\n```{language}\n{program_snippet}\n```\n"
        ),
        "diff_user.txt": DIFF_USER_TEMPLATE.format(
            search_replace_rules=prompt_sections["search_replace_rules"]
        ),
        "full_rewrite_user.txt": FULL_REWRITE_USER_TEMPLATE.replace(
            "{rewrite_goal}", rewrite_goal
        ),
    }
    for filename, content in template_files.items():
      with open(
          os.path.join(temp_prompt_dir.name, filename), "w", encoding="utf-8"
      ) as tmpl_file:
        tmpl_file.write(content)

    if "task_instruction" not in variations:
      if is_complexity:
        fallback_task = (
            "Focus on simplifying the code while maintaining high performance."
        )
      else:
        fallback_task = (
            "Suggest improvements to the program that will improve its"
            " FITNESS SCORE."
        )
      raw_task = prompt_sections.get("task", "")
      if not raw_task or "{task_instruction}" in raw_task:
        default_task = fallback_task
      else:
        default_task = raw_task
      variations["task_instruction"] = [default_task]
    variations.setdefault("focus_sentence", [""])
    variations.setdefault("trigger_chain_of_thought", ["\n\n"])
    variations.setdefault("lazy_prompt", [""])

    if hasattr(controller_config, "prompt"):
      controller_config.prompt.template_variations = variations
      controller_config.prompt.use_template_stochasticity = True

    return temp_prompt_dir


runners_lib.register_runner("openevolve", OpenEvolveRunner)
