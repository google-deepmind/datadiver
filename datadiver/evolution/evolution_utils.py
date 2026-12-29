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

"""Evolution utilities for cognitive evolution tasks."""

from collections.abc import Iterator, Mapping, Sequence
import contextlib
import json
import os
import pathlib
import time
from typing import Any

from absl import logging

_DEFAULT_DATA_DIR = (
    pathlib.Path(os.path.dirname(os.path.abspath(__file__))) / "data"
)


@contextlib.contextmanager
def track_execution_time(
    label: str, warn_threshold_sec: float = 30.0
) -> Iterator[None]:
  """Context manager that logs execution timing and slow-run warnings.

  Args:
    label: Identifier or description of the execution block (e.g. program ID).
    warn_threshold_sec: Threshold in seconds above which a warning is logged.

  Yields:
    None.
  """
  start_time = time.monotonic()
  try:
    yield
  finally:
    elapsed = time.monotonic() - start_time
    if elapsed >= warn_threshold_sec:
      logging.warning(
          "[Timing] %s took %.2fs (exceeded threshold of %.2fs)",
          label,
          elapsed,
          warn_threshold_sec,
      )
    else:
      logging.debug("[Timing] %s completed in %.2fs", label, elapsed)


def resolve_task_template_path(
    task_or_dataset: str,
    candidate_filenames: Sequence[str] = (),
    *,
    default_data_dir: str | os.PathLike[str] | None = None,
) -> str:
  """Resolves a task template `.py` file across `COGNITIVE_TEMPLATE_DIRS`.

  Probes each candidate filename across all search directories in priority
  order before falling back to lower-priority filenames so an exact prompt
  match in `default_data_dir` is not shadowed by a generic fallback in an
  override directory.

  Args:
    task_or_dataset: Either `'dataset/prompt'` (when `candidate_filenames` is
      empty) or a dataset directory name paired with `candidate_filenames`.
    candidate_filenames: Ordered filenames (such as `'comments.py'`) to probe
      under `<dir>/<task_or_dataset>/`.
    default_data_dir: Fallback `evolution/data` directory, or None to use the
      bundled `evolution/data` directory.

  Returns:
    Absolute path to the first matching template file, or the default path under
    `default_data_dir` if none exists on disk.
  """
  resolved_default_dir = (
      _DEFAULT_DATA_DIR
      if default_data_dir is None
      else pathlib.Path(os.path.abspath(os.fspath(default_data_dir)))
  )
  extra_env = os.environ.get("COGNITIVE_TEMPLATE_DIRS", "")
  search_dirs: list[pathlib.Path] = []
  seen: set[str] = set()
  default_dirs: list[str] = []
  default_dirs.append(os.fspath(resolved_default_dir))
  raw_dirs = (*extra_env.split(os.pathsep), *default_dirs)
  for raw_dir in raw_dirs:
    cleaned = raw_dir.strip()
    if cleaned:
      abs_dir = os.path.abspath(cleaned)
      if abs_dir not in seen:
        seen.add(abs_dir)
        search_dirs.append(pathlib.Path(abs_dir))

  if candidate_filenames:
    rel_candidates = [
        pathlib.Path(task_or_dataset) / name for name in candidate_filenames
    ]
  else:
    suffix = (
        task_or_dataset
        if task_or_dataset.endswith(".py")
        else f"{task_or_dataset}.py"
    )
    rel_candidates = [pathlib.Path(suffix)]

  for rel_path in rel_candidates:
    for base_dir in search_dirs:
      candidate = base_dir / rel_path
      if candidate.is_file():
        return str(candidate)
  return str(resolved_default_dir / rel_candidates[0])


def write_initial_program_info(
    output_dir: str | os.PathLike[str],
    *,
    program_id: str,
    metrics: Mapping[str, Any],
    code: str = "",
    language: str = "python",
    overwrite: bool = False,
) -> bool:
  """Persists `initial/initial_program_info.json` and optional source file.

  Args:
    output_dir: Evolution task output directory.
    program_id: Identifier of the seed program.
    metrics: Initial program metrics mapping.
    code: Optional initial program source code.
    language: Source language label (default `'python'`).
    overwrite: Whether to overwrite an existing `initial_program_info.json`.

  Returns:
    True if the initial program metadata was written, False if skipped because
    it already exists and `overwrite` is False.
  """
  initial_dir = os.path.join(os.fspath(output_dir), "initial")
  initial_info_path = os.path.join(initial_dir, "initial_program_info.json")
  if not overwrite and os.path.exists(initial_info_path):
    return False
  serialized_payload = json.dumps(
      {
          "id": program_id,
          "iteration": 0,
          "generation": 0,
          "parent_id": None,
          "metrics": dict(metrics),
          "language": language,
      },
      indent=2,
  )
  os.makedirs(initial_dir, exist_ok=True)
  with open(initial_info_path, "w", encoding="utf-8") as info_file:
    info_file.write(serialized_payload)
  if code:
    initial_code_path = os.path.join(initial_dir, "initial_program.py")
    if overwrite or not os.path.exists(initial_code_path):
      with open(initial_code_path, "w", encoding="utf-8") as code_file:
        code_file.write(code)
  return True
