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

"""Interface and factory for cognitive model evolution runners."""

import abc
import dataclasses
from typing import Any, Final

from datadiver.evolution import constants

_MULTISUBJECT_SUFFIX: Final[str] = "_multisubject"

OptimizationMode = constants.OptimizationMode


@dataclasses.dataclass(frozen=True)
class ParsedTask:
  """Structured representation of an evolution task specification."""

  dataset: str
  prompt: str
  multisubject: bool


def parse_task(task: str) -> ParsedTask:
  """Parses a task string into (dataset, prompt, multisubject).

  Args:
    task: Task specification string in the format 'dataset/prompt' (e.g.
      'example/comments' or 'example/comments_multisubject').

  Returns:
    A ParsedTask instance containing dataset, prompt, and multisubject.

  Raises:
    ValueError: If the task string does not contain a '/' delimiter.
  """
  if "/" not in task:
    raise ValueError(f"Invalid task format: {task}. Expected 'dataset/prompt'")
  dataset, prompt_part = task.split("/", 1)

  multisubject = prompt_part.endswith(_MULTISUBJECT_SUFFIX)
  prompt = prompt_part.removesuffix(_MULTISUBJECT_SUFFIX)

  return ParsedTask(dataset=dataset, prompt=prompt, multisubject=multisubject)


@dataclasses.dataclass(frozen=True)
class RunnerConfig:
  """Unified configuration for evolution runners.

  Attributes:
    task: Task specification string in 'dataset/prompt' format (e.g.
      'example/comments').
    split: Dataset split to evaluate on (e.g. 'even', 'odd', 'train', 'test').
    dataset_path: Optional path to a standardized dataset JSON file (or
      'synthetic'), or None to use environment configuration or synthetic
      fallback presets.
    api_key: Optional API key for LLM generation backends, or None to rely on
      ambient credentials in the runtime environment (e.g. GEMINI_API_KEY
      environment variable or Google LOAS/OAuth).
    config_path: Path to engine-specific YAML/JSON configuration file, or None
      to use built-in default engine settings.
    initial_program_path: Path to seed program file to start evolution from, or
      None to use the default initial program bundled with the task
      specification (e.g. 'comments.py' in the task directory).
    checkpoint_path: Path to checkpoint directory to resume evolution from, or
      None to start a fresh evolution run from scratch (generation 0).
    random_seed: Random seed for deterministic reproducibility, or None for
      non-deterministic execution (using system entropy).
    max_iterations: Maximum evolution iterations or generations, or None to run
      unbounded until natural convergence or the engine's internal stopping
      criteria.
    max_subjects: Maximum subjects to evaluate as an integer limit, or 'all' to
      evaluate all available subjects (defaults to
      constants.DEFAULT_MAX_SUBJECTS).
    max_restarts: Maximum optimization restarts upon failure (defaults to
      constants.DEFAULT_MAX_RESTARTS).
    n_converged_to_best: Number of restarts that must converge to the best score
      before early stopping (defaults to constants.DEFAULT_N_CONVERGED_TO_BEST).
    evaluation_server_target: Address of the remote gRPC evaluation server (e.g.
      'localhost:10000' or BNS path), or None to execute program evaluations
      locally in-process.
    checkpoint_interval: Number of iterations between periodic checkpoints, or
      None to use the engine's default checkpoint interval.
    timeout: Overall wall-clock timeout in seconds for the evolution run, or
      None to use the engine or environment default.
    optimization_mode: Optimization objective mode (OptimizationMode.FITNESS or
      OptimizationMode.COMPLEXITY; defaults to
      constants.DEFAULT_OPTIMIZATION_MODE).
    prompt_md_path: Path to custom markdown prompt template file, or None to use
      the default prompt template associated with the task.
    prompt_config_path: Path to custom prompt JSON configuration file, or None
      to use the default prompt configuration associated with the task.
    min_fitness: Minimum fitness threshold required for candidate acceptance
      (defaults to constants.DEFAULT_MIN_FITNESS).
    complexity_metric: Metric name used to penalize program complexity (defaults
      to constants.DEFAULT_COMPLEXITY_METRIC).
  """

  task: str
  split: str
  dataset_path: str | None = None
  api_key: str | None = None
  config_path: str | None = None
  initial_program_path: str | None = None
  checkpoint_path: str | None = None
  random_seed: int | None = None
  max_iterations: int | None = None
  max_subjects: int | str = constants.DEFAULT_MAX_SUBJECTS
  max_restarts: int = constants.DEFAULT_MAX_RESTARTS
  n_converged_to_best: int = constants.DEFAULT_N_CONVERGED_TO_BEST
  evaluation_server_target: str | None = None
  checkpoint_interval: int | None = None
  timeout: int | None = None
  optimization_mode: OptimizationMode | str = (
      constants.DEFAULT_OPTIMIZATION_MODE
  )
  prompt_md_path: str | None = None
  prompt_config_path: str | None = None
  min_fitness: float = constants.DEFAULT_MIN_FITNESS
  complexity_metric: str = constants.DEFAULT_COMPLEXITY_METRIC

  def __post_init__(self) -> None:
    if not isinstance(self.optimization_mode, OptimizationMode):
      object.__setattr__(
          self, "optimization_mode", OptimizationMode(self.optimization_mode)
      )

  @property
  def dataset(self) -> str:
    """The dataset name extracted from the task specification."""
    return parse_task(self.task).dataset

  @property
  def prompt(self) -> str:
    """The prompt name extracted from the task specification."""
    return parse_task(self.task).prompt

  @property
  def multisubject(self) -> bool:
    """Whether the task specification specifies multisubject mode."""
    return parse_task(self.task).multisubject


class EvolutionRunner(abc.ABC):
  """Abstract base class for evolution runners."""

  @abc.abstractmethod
  def run(
      self,
      config: RunnerConfig,
      output_dir: str,
  ) -> dict[str, Any]:
    """Runs the evolution loop and returns results.

    Args:
      config: Runner configuration.
      output_dir: Directory to save results and checkpoints.

    Returns:
      A dictionary containing final evolution results.
    """
    pass


_runner_registry: dict[str, type[EvolutionRunner]] = {}


def register_runner(engine: str, runner_cls: type[EvolutionRunner]) -> None:
  """Registers an evolution runner class for a given engine name.

  Args:
    engine: The name of the engine (e.g. 'openevolve', 'alphaevolve').
    runner_cls: The EvolutionRunner subclass to associate with the engine name.
  """
  _runner_registry[engine] = runner_cls


def get_registered_engines() -> list[str]:
  """Returns a sorted list of registered engine names."""
  return sorted(_runner_registry)


def create_runner(engine: str) -> EvolutionRunner:
  """Factory function to instantiate the specified evolution runner.

  Args:
    engine: The name of the engine (e.g. 'openevolve', 'alphaevolve').

  Returns:
    An instance of EvolutionRunner.

  Raises:
    ValueError: If the engine has not been registered.
  """
  runner_cls = _runner_registry.get(engine)
  if runner_cls is None:
    available = get_registered_engines()
    raise ValueError(
        f"Unknown or unregistered evolution engine: '{engine}'. "
        f"Available engines: {available}"
    )
  return runner_cls()
