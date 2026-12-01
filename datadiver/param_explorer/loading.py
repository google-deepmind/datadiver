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

"""Model file loading and fit JSON serialization for param explorer.

Supports loading standalone `.py` model files (including user-added custom
models) and serializing/deserializing precomputed parameter fits to/from JSON.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import importlib.util
import inspect
import json
import math
import pathlib
from typing import Any, TypedDict, cast
import uuid

from datadiver.library import code_metrics
import jax
import numpy as np
import pandas as pd


@dataclasses.dataclass
class LoadedModelModule:
  """Container for a dynamically loaded standalone `.py` model module.

  Attributes:
    module: Imported Python module object.
    path: Path to the `.py` file.
    programs: Ordered list of `(display_label, program_name)` pairs.
    program_info: Mapping from `program_name` to metadata dict (`param_names`,
      `param_transforms`, `state_names`).
    functions: Mapping from `program_name` to raw Python callable.
    jitted_functions: Mapping from `program_name` to `jax.jit`-compiled
      callable.
    sources: Mapping from `program_name` to the function's source code, captured
      when the file is loaded so that later edits to the file do not change it.
  """

  module: Any
  path: str
  programs: list[tuple[str, str]]
  program_info: dict[str, dict[str, Any]]
  functions: dict[str, Callable[..., Any]]
  jitted_functions: dict[str, Callable[..., Any]]
  sources: dict[str, str]

  def resolve_model_fun(self, program_name: str) -> Callable[..., Any] | None:
    """Returns the cached `jax.jit`-compiled function for `program_name`."""
    return self.jitted_functions.get(program_name)

  def get_program_info(self, program_name: str) -> dict[str, Any] | None:
    """Returns metadata dict for `program_name`, or None if not declared."""
    return self.program_info.get(program_name)


def _is_model_function(obj: Any, module_name: str) -> bool:
  """Returns True if `obj` is a top-level model function in `module_name`."""
  if not inspect.isfunction(obj):
    return False
  if getattr(obj, '__module__', None) != module_name:
    return False
  if obj.__name__.startswith('_'):
    return False
  try:
    sig = inspect.signature(obj)
  except (TypeError, ValueError):
    return False
  param_names = list(sig.parameters.keys())
  return (
      len(param_names) >= 2
      and param_names[0] == 'params'
      and (param_names[1] == 'agent_state' or 'agent_state' in param_names)
  )


def load_model_module_from_file(
    py_path: str | pathlib.Path,
) -> LoadedModelModule:
  """Loads or reloads a standalone `.py` model file and discovers all models.

  Discovers programs declared in `PROGRAMS` (a list of `(display_label,
  func_name)` pairs) as well as any additional top-level functions in the file
  whose signature takes `(params, agent_state, ...)` (allowing users to add
  custom models directly to the `.py` file and reload).

  Args:
    py_path: Path to the `.py` model file.

  Returns:
    A `LoadedModelModule` with compiled functions and metadata.

  Raises:
    FileNotFoundError: If `py_path` does not exist.
    RuntimeError: If module spec creation fails.
  """
  path_obj = pathlib.Path(py_path)
  if not path_obj.exists():
    raise FileNotFoundError(f'Model file not found: {path_obj}')

  unique_mod_name = f'datadiver_dynamic_models_{uuid.uuid4().hex}'
  spec = importlib.util.spec_from_file_location(unique_mod_name, str(path_obj))
  if spec is None or spec.loader is None:
    raise RuntimeError(f'Could not create module spec for {path_obj}')

  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)

  raw_prog_info = getattr(module, 'PROGRAM_INFO', {}) or {}
  program_info: dict[str, dict[str, Any]] = {
      str(k): dict(v)
      for k, v in raw_prog_info.items()
      if isinstance(v, Mapping)
  }

  functions: dict[str, Callable[..., Any]] = {}
  jitted_functions: dict[str, Callable[..., Any]] = {}
  sources: dict[str, str] = {}
  for attr_name, obj in inspect.getmembers(module):
    if _is_model_function(obj, unique_mod_name):
      functions[attr_name] = obj
      jitted_functions[attr_name] = jax.jit(obj)
      sources[attr_name] = inspect.getsource(obj)

  programs: list[tuple[str, str]] = []
  seen_names: set[str] = set()
  declared_programs = getattr(module, 'PROGRAMS', None)
  if isinstance(declared_programs, Sequence):
    for item in declared_programs:
      if isinstance(item, (list, tuple)) and len(item) == 2:
        label, name = str(item[0]), str(item[1])
        if name in functions and name not in seen_names:
          programs.append((label, name))
          seen_names.add(name)

  # Append any user-defined model functions in source definition order.
  user_funcs = [
      (name, fn) for name, fn in functions.items() if name not in seen_names
  ]
  user_funcs.sort(
      key=lambda item: int(
          getattr(getattr(item[1], '__code__', None), 'co_firstlineno', 0)
      )
  )
  for name, _ in user_funcs:
    programs.append((name, name))
    seen_names.add(name)

  return LoadedModelModule(
      module=module,
      path=str(path_obj),
      programs=programs,
      program_info=program_info,
      functions=functions,
      jitted_functions=jitted_functions,
      sources=sources,
  )


def infer_num_params(
    model_module: LoadedModelModule,
    program_name: str,
) -> int:
  """Infers the number of parameters expected by a loaded program.

  Uses the length of `param_names` in the program's `PROGRAM_INFO` entry if
  present, and otherwise the highest constant `params[i]` index used in the
  source captured when the model file was loaded.

  Args:
    model_module: Loaded model file that defines `program_name`.
    program_name: Name of the model function in `model_module`.

  Returns:
    The number of parameters.

  Raises:
    ValueError: If the count cannot be inferred from the source.
  """
  prog_info = model_module.get_program_info(program_name)
  if prog_info and 'param_names' in prog_info:
    return max(1, len(prog_info['param_names']))

  n_used = code_metrics.get_n_params_used(model_module.sources[program_name])
  if n_used <= 0:
    raise ValueError(
        f'Could not infer the number of parameters of {program_name!r} from '
        'its source. Declare `param_names` for it in PROGRAM_INFO.'
    )
  return n_used


def default_synthetic_params(
    model_module: LoadedModelModule,
    program_name: str,
) -> np.ndarray:
  """Builds default `(3, n_params)` raw parameter bounds for unfitted models."""
  n_params = infer_num_params(model_module, program_name)
  return np.vstack([
      np.full((1, n_params), -2.0, dtype=float),
      np.zeros((1, n_params), dtype=float),
      np.full((1, n_params), 2.0, dtype=float),
  ])


class SubjectSummary(TypedDict, total=False):
  """Fit results for one subject, as stored in a `summaries` dict.

  Every key is optional: ablation rows, for example, carry only
  `normalized_likelihood`. Functions that need a key say so.

  Attributes:
    params_full: Raw (untransformed) parameters fitted to all of the subject's
      data, shape `(n_params,)`.
    normalized_likelihood: Per-trial geometric-mean likelihood of the subject's
      choices under the fit.
    train_ll_full: Summed negative log-likelihood of the subject's trials under
      the full-data fit.
    n_valid_trials: Number of non-padded trials behind `train_ll_full`.
    eval_norm_lik_0_sess: Per-session normalized likelihoods from the first
      cross-validation fold.
    eval_norm_lik_1_sess: Per-session normalized likelihoods from the second
      cross-validation fold.
  """

  params_full: np.ndarray
  normalized_likelihood: float
  train_ll_full: float
  n_valid_trials: int
  eval_norm_lik_0_sess: Sequence[float]
  eval_norm_lik_1_sess: Sequence[float]


# Per-subject fit results keyed by subject ID, as an int or a digit string such
# as `'4'` (JSON round trips turn keys into strings).
Summaries = Mapping[int | str, SubjectSummary]


def sort_subject_keys(keys: Iterable[Any]) -> list[Any]:
  """Sorts subject keys numerically for integer-like keys, then lexically."""
  return sorted(
      keys,
      key=lambda k: (0, int(str(k))) if str(k).isdigit() else (1, str(k)),
  )


def filter_summaries_to_training_subjects(
    summaries: Summaries,
) -> dict[int | str, SubjectSummary]:
  """Keeps only the training subjects in a `summaries` dict.

  Training subjects are the even-numbered ones (`0, 2, 4, ...`). Keys that are
  not integer-like fall back to every other key in sorted order.

  Args:
    summaries: Per-subject fit results. Values are passed through unchanged.

  Returns:
    A new dict holding only the training subjects, with digit-string keys
    converted to ints.
  """
  sorted_keys = sort_subject_keys(summaries)
  filtered: dict[int | str, SubjectSummary] = {}
  for pos_idx, k in enumerate(sorted_keys):
    is_even = int(str(k)) % 2 == 0 if str(k).isdigit() else pos_idx % 2 == 0
    if is_even:
      norm_key: int | str = int(str(k)) if str(k).isdigit() else str(k)
      filtered[norm_key] = summaries[k]
  return filtered


def get_full_data_params(
    summaries: Summaries,
    training_subjects_only: bool = False,
) -> np.ndarray:
  """Extracts `params_full` arrays from full-data fitting summaries.

  Args:
    summaries: Per-subject fit results; every value needs `'params_full'`.
    training_subjects_only: If True, includes only even-indexed training
      subjects (`subject_id % 2 == 0`).

  Returns:
    Array of shape `(n_subjects, n_params)`, ordered by `subject_id`.
  """
  if training_subjects_only:
    summaries = filter_summaries_to_training_subjects(summaries)
  sorted_keys = sort_subject_keys(summaries)
  if not sorted_keys:
    return np.empty((0, 0), dtype=float)
  return np.array(
      [summaries[k]['params_full'] for k in sorted_keys], dtype=float
  )


def _json_safe(obj: Any) -> Any:
  """Recursively converts numpy arrays/scalars and NaNs into JSON-safe objects."""
  if isinstance(obj, np.ndarray):
    return _json_safe(obj.tolist())
  if isinstance(obj, (np.floating, float)):
    val = float(obj)
    return None if (math.isnan(val) or math.isinf(val)) else val
  if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
    return int(obj)
  if isinstance(obj, (np.bool_, bool)):
    return bool(obj)
  if isinstance(obj, Mapping):
    return {str(k): _json_safe(v) for k, v in obj.items()}
  if isinstance(obj, (list, tuple)):
    return [_json_safe(v) for v in obj]
  return obj


# Float summary keys whose missing values are stored as JSON null and restored
# as NaN.
_NAN_FLOAT_KEYS = ('normalized_likelihood', 'train_ll_full')


def _serialize_summaries(
    summaries: Summaries,
    training_subjects_only: bool = True,
) -> dict[str, dict[str, Any]]:
  """Serializes per-subject fit summaries to JSON-compatible dicts.

  Keeps every `SubjectSummary` key present in a summary and drops other keys.

  Args:
    summaries: Per-subject fit results.
    training_subjects_only: If True, keeps only even-numbered training
      subjects.

  Returns:
    Dict mapping stringified subject ID to that subject's JSON-safe summary.
  """
  target = (
      filter_summaries_to_training_subjects(summaries)
      if training_subjects_only
      else summaries
  )
  out: dict[str, dict[str, Any]] = {}
  for k, item in target.items():
    if not isinstance(item, Mapping):
      continue
    fields = cast(Mapping[str, Any], item)
    entry: dict[str, Any] = {}
    for key in SubjectSummary.__annotations__:
      if key not in fields:
        continue
      value = fields[key]
      if value is None and key not in _NAN_FLOAT_KEYS:
        continue
      if key == 'params_full':
        value = np.asarray(value)
      entry[key] = _json_safe(value)
    out[str(k)] = entry
  return out


def _deserialize_summaries(
    raw_summaries: Mapping[str, Any],
) -> dict[int | str, SubjectSummary]:
  """Restores per-subject fit summaries from parsed JSON."""
  out: dict[int | str, SubjectSummary] = {}
  for k, item in raw_summaries.items():
    if not isinstance(item, Mapping):
      continue
    norm_key: int | str = int(k) if str(k).isdigit() else str(k)
    entry: dict[str, Any] = dict(item)
    if entry.get('params_full') is not None:
      entry['params_full'] = np.array(
          [np.nan if v is None else float(v) for v in entry['params_full']],
          dtype=float,
      )
    for key in _NAN_FLOAT_KEYS:
      if key in entry:
        val = entry[key]
        entry[key] = np.nan if val is None else float(val)
    out[norm_key] = cast(SubjectSummary, entry)
  return out


def save_fits_json(
    path: str | pathlib.Path,
    fits_df: pd.DataFrame,
    training_subjects_only: bool = True,
) -> None:
  """Saves precomputed model fits to a JSON file.

  Args:
    path: Destination `.json` file path.
    fits_df: DataFrame of full-data fits (`program_name`, `ref_id`, `title`,
      `summaries`, optional `agent_source`).
    training_subjects_only: If True, filters `summaries` to even-indexed
      training subjects (`0, 2, 4, ...`).
  """
  fits_records = []
  for _, row in fits_df.iterrows():
    fits_records.append({
        'program_name': str(row.get('program_name', row.get('ref_id', ''))),
        'ref_id': str(row.get('ref_id', row.get('program_name', ''))),
        'title': str(row.get('title', row.get('program_name', ''))),
        'agent_source': str(row.get('agent_source', '') or ''),
        'summaries': _serialize_summaries(
            row.get('summaries', {}) or {},
            training_subjects_only=training_subjects_only,
        ),
    })

  payload = {
      'format_version': 1,
      'training_subjects_only': bool(training_subjects_only),
      'fits': fits_records,
  }
  out_path = pathlib.Path(path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def load_fits_json(
    path: str | pathlib.Path,
) -> pd.DataFrame:
  """Loads precomputed model fits from a JSON file.

  Args:
    path: Source `.json` file path written by `save_fits_json`.

  Returns:
    DataFrame of fits with deserialized `summaries`.
  """
  in_path = pathlib.Path(path)
  payload = json.loads(in_path.read_text(encoding='utf-8'))

  def _restore_rows(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if not records:
      return pd.DataFrame()
    restored = []
    for rec in records:
      row_dict = dict(rec)
      row_dict['summaries'] = _deserialize_summaries(
          rec.get('summaries', {}) or {}
      )
      restored.append(row_dict)
    return pd.DataFrame(restored)

  return _restore_rows(payload.get('fits', []))
