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

"""Dataset utilities, formatting algorithms, and helper functions."""

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import itertools
import json
import os
import pathlib
import time
from typing import Any, Literal, TypeVar, cast

from datadiver.library import choice_prediction_dataset
from datadiver.library import jax_model_fitting
from datadiver.library import neuro_dataset
import jax
import numpy as np

# Preserves dataset types across with_subject_id (including arbitrary
# NeuroDataset subclasses) and NeuroDataset vs BehavioralChoiceDataset across
# zipper_merge_datasets and merge_datasets.
_DatasetT = TypeVar("_DatasetT", bound=neuro_dataset.NeuroDataset)
_SENTINEL = object()
SplitType = Literal["all", "even", "odd"]

format_data_for_next_choice_prediction = (
    choice_prediction_dataset.format_data_for_next_choice_prediction
)
dataset_from_dictionary = neuro_dataset.BehavioralChoiceDataset.from_dictionary


def zipper_merge_lists(
    list0: Sequence[Any], list1: Sequence[Any]
) -> list[Any]:
  """Merges two sequences in alternating (zipper) order."""
  zipped_list: list[Any] = []
  for item_0, item_1 in itertools.zip_longest(
      list0, list1, fillvalue=_SENTINEL
  ):
    if item_0 is not _SENTINEL:
      zipped_list.append(item_0)
    if item_1 is not _SENTINEL:
      zipped_list.append(item_1)
  return zipped_list


def get_indices_from_split(split: SplitType, n_items: int) -> list[int]:
  """Returns zero-based indices selected by a split specification.

  Args:
    split: Split selector (`'all'`, `'even'`, or `'odd'`).
    n_items: Total number of items available (`> 0`).

  Returns:
    Ordered list of selected indices in `[0, n_items)`.

  Raises:
    ValueError: If `n_items <= 0` or `split` is not a recognized split selector.
  """
  if n_items <= 0:
    raise ValueError(f"n_items must be positive; got {n_items}.")
  if split == "all":
    return list(range(n_items))
  if split == "even":
    return list(range(0, n_items, 2))
  if split == "odd":
    return list(range(1, n_items, 2))
  raise ValueError(f"Invalid split: {split!r}")


def pad_and_concatenate(
    arrays: Sequence[np.ndarray], axis: int = 0, pad_value: Any = -1
) -> np.ndarray:
  """Pads arrays to match along non-concatenation axes and concatenates them."""
  if not arrays:
    raise ValueError("arrays must not be empty.")
  np_arrays = [np.asarray(arr) for arr in arrays]
  ndim = np_arrays[0].ndim
  if any(arr.ndim != ndim for arr in np_arrays):
    raise ValueError("All arrays must have the same number of dimensions.")
  if not -ndim <= axis < ndim:
    raise ValueError(f"Invalid axis {axis} for {ndim}-dimensional arrays.")
  axis %= ndim

  shape = [max(sizes) for sizes in zip(*(a.shape for a in np_arrays))]
  shape[axis] = sum(arr.shape[axis] for arr in np_arrays)
  result = np.empty(shape, dtype=np.result_type(*np_arrays))
  start = 0
  for arr in np_arrays:
    stop = start + arr.shape[axis]
    block = result[(slice(None),) * axis + (slice(start, stop),)]
    if arr.shape == block.shape:
      block[...] = arr
    elif arr.dtype == result.dtype and np.isscalar(pad_value):
      # Write directly into the final array instead of retaining a padded
      # copy of every session until concatenation.
      block.fill(pad_value)
      block[tuple(slice(n) for n in arr.shape)] = arr
    else:
      # Preserve per-axis constants and casting to the input dtype before
      # promotion, with at most one padded input alive at a time.
      pad_width = [(0, m - n) for m, n in zip(block.shape, arr.shape)]
      block[...] = np.pad(arr, pad_width, constant_values=pad_value)
    start = stop
  return result


def padding_matrix(dictionary: Mapping[str, Any]) -> np.ndarray | None:
  """Returns boolean padding mask `(n_sessions, n_trials)`, or `None`."""
  if "padding" in dictionary:
    return np.asarray(dictionary["padding"], dtype=bool)
  if "ignore" in dictionary:
    ignore = np.asarray(dictionary["ignore"], dtype=bool)
    if "instructed" in dictionary:
      instructed = np.asarray(dictionary["instructed"]).astype(int) >= 1
      return ignore & ~instructed
    return ignore
  return None


def with_subject_id(dataset: _DatasetT, subject_id: int) -> _DatasetT:
  """Returns a copy of `dataset` with every session labeled as `subject_id`."""
  subject_id = int(subject_id)
  new_dict = {
      **dataset.dictionary,
      "subject_id": np.full(dataset.n_sessions, subject_id, dtype=int),
  }
  return dataclasses.replace(
      dataset,
      dictionary=new_dict,
      has_subject_index=True,
  )


def zipper_merge_datasets(
    dataset0: _DatasetT,
    dataset1: _DatasetT,
    agent_signature: Sequence[neuro_dataset.ArgSpec] | None = None,
    task_type: neuro_dataset.TaskType | None = None,
) -> _DatasetT:
  """Merges two datasets by interleaving their sessions."""
  dict0 = dataset0.dictionary
  dict1 = dataset1.dictionary
  all_keys = set(dict0.keys()).intersection(set(dict1.keys()))
  all_keys.discard("scalar_names")

  merged_dict: dict[str, Any] = {}
  if "scalar_names" in dict0:
    merged_dict["scalar_names"] = list(dict0["scalar_names"])
  for key in all_keys:
    val0 = np.asarray(dict0[key])
    val1 = np.asarray(dict1[key])
    pad_val = neuro_dataset.PADDING_VALUES.get(key, -1)
    if val0.ndim >= 1 and val1.ndim >= 1:
      val0_padded, val1_padded = _pad_arrays_to_match_non_axis0(
          val0, val1, pad_val
      )
      n0, n1 = val0_padded.shape[0], val1_padded.shape[0]
      n_min = min(n0, n1)
      dtype = np.result_type(val0_padded.dtype, val1_padded.dtype)
      interleaved = np.empty(
          (n0 + n1, *val0_padded.shape[1:]), dtype=dtype
      )
      if n_min > 0:
        interleaved[0 : 2 * n_min : 2] = val0_padded[:n_min]
        interleaved[1 : 2 * n_min : 2] = val1_padded[:n_min]
      if n0 > n1:
        interleaved[2 * n_min :] = val0_padded[n_min:]
      elif n1 > n0:
        interleaved[2 * n_min :] = val1_padded[n_min:]
      merged_dict[key] = interleaved
    else:
      merged_dict[key] = val0

  task = task_type or dataset0.task_type
  has_subj = dataset0.has_subject_index or dataset1.has_subject_index
  is_choice = "choice" in merged_dict and (
      isinstance(dataset0, neuro_dataset.BehavioralChoiceDataset)
      or isinstance(dataset1, neuro_dataset.BehavioralChoiceDataset)
      or agent_signature is not None
  )
  if is_choice:
    if agent_signature is not None:
      sig = tuple(agent_signature)
    elif isinstance(dataset0, neuro_dataset.BehavioralChoiceDataset):
      sig = dataset0.agent_signature
    elif isinstance(dataset1, neuro_dataset.BehavioralChoiceDataset):
      sig = dataset1.agent_signature
    else:
      sig = neuro_dataset.DEFAULT_AGENT_SIGNATURE
    result = neuro_dataset.BehavioralChoiceDataset(
        dictionary=merged_dict,
        agent_signature=sig,
        has_subject_index=has_subj,
        task_type=task,
    )
  else:
    result = neuro_dataset.NeuroDataset(
        dictionary=merged_dict,
        has_subject_index=has_subj,
        task_type=task,
    )
  return cast(_DatasetT, result)


def merge_datasets(
    datasets: Sequence[_DatasetT],
    agent_signature: Sequence[neuro_dataset.ArgSpec] | None = None,
    task_type: neuro_dataset.TaskType | None = None,
) -> _DatasetT:
  """Concatenates multiple datasets along the session dimension."""
  if not datasets:
    raise ValueError("Cannot merge an empty sequence of datasets.")
  if len(datasets) == 1 and agent_signature is None and task_type is None:
    return datasets[0]

  first = datasets[0]
  shared_keys = set(first.dictionary.keys())
  for ds in datasets[1:]:
    shared_keys.intersection_update(ds.dictionary.keys())

  merged_dict: dict[str, Any] = {}
  for key in shared_keys:
    if key == "scalar_names":
      merged_dict[key] = first.dictionary[key]
      continue
    arrays = [np.asarray(ds.dictionary[key]) for ds in datasets]
    if all(
        arr.ndim >= 1 and arr.shape[1:] == arrays[0].shape[1:]
        for arr in arrays
    ):
      merged_dict[key] = np.concatenate(arrays, axis=0)
    else:
      pad_val = neuro_dataset.PADDING_VALUES.get(key, -1)
      merged_dict[key] = pad_and_concatenate(arrays, axis=0, pad_value=pad_val)

  task = task_type or first.task_type
  has_subj = any(ds.has_subject_index for ds in datasets)
  is_choice = "choice" in merged_dict and (
      any(
          isinstance(ds, neuro_dataset.BehavioralChoiceDataset)
          for ds in datasets
      )
      or agent_signature is not None
  )
  if is_choice:
    if agent_signature is not None:
      sig = tuple(agent_signature)
    else:
      sig = neuro_dataset.DEFAULT_AGENT_SIGNATURE
      for ds in datasets:
        if isinstance(ds, neuro_dataset.BehavioralChoiceDataset):
          sig = ds.agent_signature
          break
    result = neuro_dataset.BehavioralChoiceDataset(
        dictionary=merged_dict,
        agent_signature=sig,
        has_subject_index=has_subj,
        task_type=task,
    )
  else:
    result = neuro_dataset.NeuroDataset(
        dictionary=merged_dict,
        has_subject_index=has_subj,
        task_type=task,
    )
  return cast(_DatasetT, result)


def save_dataset_json(
    dataset: neuro_dataset.BehavioralChoiceDataset,
    path: str | pathlib.Path,
) -> None:
  """Serializes a `BehavioralChoiceDataset` to a standardized JSON file."""
  if not dataset.task_type:
    raise ValueError(
        "dataset.task_type must be explicitly set before saving to JSON."
    )
  if not dataset.agent_signature:
    raise ValueError(
        "dataset.agent_signature must be explicitly set before saving to JSON."
    )
  payload: dict[str, Any] = {
      "schema_version": "1.0",
      "task_type": dataset.task_type,
      "agent_signature": [
          spec.to_dict() for spec in dataset.agent_signature
      ],
      "has_subject_index": dataset.has_subject_index,
      **_serialize_dictionary(dataset.dictionary),
  }
  text = json.dumps(payload, allow_nan=False)
  path_obj = pathlib.Path(path)
  path_obj.parent.mkdir(parents=True, exist_ok=True)
  path_obj.write_text(text, encoding="utf-8")


def _read_dataset_json(
    path: str,
) -> neuro_dataset.BehavioralChoiceDataset:
  """Parses a `BehavioralChoiceDataset` from a standardized JSON file."""
  text = pathlib.Path(path).read_text(encoding="utf-8")
  payload = json.loads(text)
  task_type = payload.get("task_type")
  if not task_type:
    raise ValueError(
        f'Dataset JSON {path} is missing required "task_type" field.'
    )
  sig_raw = payload.get("agent_signature")
  if not sig_raw:
    raise ValueError(
        f'Dataset JSON {path} is missing required "agent_signature" field.'
    )
  agent_signature = tuple(
      neuro_dataset.ArgSpec.from_dict(spec) for spec in sig_raw
  )
  has_subject_index = bool(payload.get("has_subject_index", False))
  dictionary = _deserialize_dictionary(payload)
  return neuro_dataset.BehavioralChoiceDataset.from_dictionary(
      dictionary,
      agent_signature=agent_signature,
      task_type=neuro_dataset.to_task_type(task_type),
      has_subject_index=has_subject_index,
  )


@functools.lru_cache(maxsize=8)
def _load_cached_dataset_json(
    resolved_path: str,
    modified_time_ns: int,
    file_size_bytes: int,
    inode: int,
) -> neuro_dataset.BehavioralChoiceDataset:
  """Loads and caches a read-only dataset JSON keyed on file metadata."""
  del modified_time_ns, file_size_bytes, inode
  dataset = _read_dataset_json(resolved_path)
  for leaf in jax.tree_util.tree_leaves(dataset.dictionary):
    if isinstance(leaf, np.ndarray):
      leaf.setflags(write=False)
  return dataset


def load_dataset_json(
    path: str | os.PathLike[str],
    *,
    subject_i: int | None = None,
    split: SplitType | None = None,
    max_subjects: int | None = None,
    use_cache: bool = True,
) -> neuro_dataset.BehavioralChoiceDataset:
  """Loads a full, single-subject, or split-filtered dataset from JSON.

  Args:
    path: Path to a standardized dataset JSON file (created with
      `save_dataset_json`).
    subject_i: Optional zero-based subject index to extract, or `None` to return
      all/split subjects.
    split: Optional subject split selector (`'all'`, `'even'`, or `'odd'`) used
      when `subject_i` is `None`. When both `split` and `max_subjects` are
      `None`, returns the full dataset directly.
    max_subjects: Optional positive cap on the number of returned subjects when
      `subject_i` is `None`.
    use_cache: If True (default), caches the parsed full dataset in an LRU cache
      keyed on resolved path, file modification time, size, and inode. Cached
      NumPy arrays are marked read-only.

  Returns:
    The requested `BehavioralChoiceDataset`.

  Raises:
    ValueError: If `path` is empty, `max_subjects` is non-positive, the
      requested `split` selects no subjects, or the JSON payload is missing
      required fields.
    FileNotFoundError: If `path` does not exist on disk.
    IndexError: If `subject_i` is out of range for the dataset's subjects.
  """
  raw_path = os.fspath(path).strip()
  if not raw_path:
    raise ValueError(
        "path must be a non-empty path to a standardized dataset JSON file."
    )
  if max_subjects is not None and max_subjects <= 0:
    raise ValueError(f"max_subjects must be positive; got {max_subjects}.")

  path_obj = pathlib.Path(raw_path)
  if not path_obj.is_file():
    raise FileNotFoundError(f"Dataset JSON not found: {path_obj}")

  if use_cache:
    resolved_path = path_obj.resolve()
    file_stat = resolved_path.stat()
    full_dataset = _load_cached_dataset_json(
        str(resolved_path),
        file_stat.st_mtime_ns,
        file_stat.st_size,
        file_stat.st_ino,
    )
  else:
    full_dataset = _read_dataset_json(str(path_obj))

  available_ids = full_dataset.subject_ids
  if subject_i is not None:
    if 0 <= subject_i < len(available_ids):
      return full_dataset.get_subject(available_ids[subject_i])
    raise IndexError(
        f"Subject index {subject_i} out of range for"
        f" {len(available_ids)} subjects."
    )

  if split is None and max_subjects is None:
    return full_dataset

  indices = get_indices_from_split(
      "all" if split is None else split, len(available_ids)
  )
  if max_subjects is not None:
    indices = indices[:max_subjects]
  if not indices:
    raise ValueError(
        f"Split {split!r} selected 0 subjects from"
        f" {len(available_ids)} available."
    )
  return full_dataset.filter_by_subjects([available_ids[i] for i in indices])


def fit_dataset_subjects(
    dataset: neuro_dataset.BehavioralChoiceDataset,
    agent_fun: jax_model_fitting.ChoicePredictionAgentFunction,
    *,
    n_params: int = 10,
    subject_ids: Sequence[int] | None = None,
    seed: int = 0,
    verbose: bool = True,
    **fit_kwargs: Any,
) -> dict[str, Any]:
  """Fits an agent function per subject across sessions.

  Args:
    dataset: Behavioral choice dataset to fit.
    agent_fun: JAX agent function to fit.
    n_params: Number of free parameters in `agent_fun`.
    subject_ids: Optional subset of subject IDs to fit. Defaults to all
      subjects in `dataset` (or a single pooled fit when `dataset` has no
      subject index).
    seed: Base random seed for parameter initialization.
    verbose: If True, prints per-subject progress, normalized likelihood, and
      elapsed time.
    **fit_kwargs: Additional keyword arguments forwarded to
      `jax_model_fitting.fit_choice_prediction_model`.

  Returns:
    Dictionary containing `params_by_subject`, `nll_by_subject`,
    `normalized_likelihood_by_subject`, and `subject_ids`.
  """
  expected_shape = fit_kwargs.pop("expected_output_shape", (dataset.n_arms,))
  pooled = not dataset.has_subject_index and subject_ids is None
  if pooled:
    target_ids: tuple[int, ...] = (0,)
  elif subject_ids is not None:
    target_ids = tuple(int(sid) for sid in subject_ids)
  else:
    target_ids = tuple(int(sid) for sid in dataset.subject_ids)

  if not target_ids:
    raise ValueError(
        "No subjects to fit: `subject_ids` is empty or the dataset has no"
        " subject IDs."
    )

  if verbose:
    if pooled:
      print(
          f"Fitting pooled dataset ({dataset.n_sessions} sessions,"
          f" n_params={n_params})...",
          flush=True,
      )
    else:
      print(
          f"Fitting {len(target_ids)} subject(s) {list(target_ids)}"
          f" (n_params={n_params})...",
          flush=True,
      )

  params_list: list[np.ndarray] = []
  nll_list: list[float] = []
  norm_ll_list: list[float] = []
  t_start = time.perf_counter()

  for idx, sid in enumerate(target_ids):
    t_subj = time.perf_counter()
    subj_ds = dataset if pooled else dataset.get_subject(sid)
    cp_ds = subj_ds.to_choice_prediction_dataset()
    params, nll = jax_model_fitting.fit_choice_prediction_model(
        agent_fun=agent_fun,
        dataset=cp_ds,
        rng=jax.random.PRNGKey(seed + idx),
        n_params=n_params,
        expected_output_shape=expected_shape,
        verbose=False,
        **fit_kwargs,
    )
    n_trials_total = int(np.sum(np.logical_not(np.asarray(cp_ds.next_ignore))))
    norm_ll = (
        float(np.exp(-float(nll) / n_trials_total))
        if n_trials_total > 0
        else np.nan
    )
    params_list.append(np.asarray(params))
    nll_list.append(float(nll))
    norm_ll_list.append(norm_ll)

    if verbose:
      elapsed = time.perf_counter() - t_subj
      label = "Pooled" if pooled else f"Subject {sid}"
      print(
          f"  [{idx + 1}/{len(target_ids)}] {label}"
          f" ({subj_ds.n_sessions} sessions, {n_trials_total} trials):"
          f" norm_ll={norm_ll:.4f}, nll={float(nll):.2f} ({elapsed:.1f}s)",
          flush=True,
      )

  if verbose and len(target_ids) > 1:
    total_elapsed = time.perf_counter() - t_start
    mean_norm_ll = float(np.nanmean(norm_ll_list))
    print(
        f"Finished fitting {len(target_ids)} subjects in"
        f" {total_elapsed:.1f}s (mean norm_ll={mean_norm_ll:.4f}).",
        flush=True,
    )

  return {
      "params_by_subject": np.stack(params_list, axis=0),
      "nll_by_subject": np.array(nll_list, dtype=float),
      "normalized_likelihood_by_subject": np.array(norm_ll_list, dtype=float),
      "subject_ids": target_ids,
  }


def make_synthetic_neuro_dataset(
    n_sessions: int = 1,
    n_trials: int = 100,
    *,
    n_choices: int = 2,
    n_subjects: int | None = None,
    reward_type: Literal["binary", "continuous"] = "binary",
    extra_fields: Sequence[str] = (),
    shifted_extra_fields: Sequence[str] = (),
    task_type: neuro_dataset.TaskType | None = None,
    seed: int = 42,
) -> neuro_dataset.BehavioralChoiceDataset:
  """Generates a synthetic BehavioralChoiceDataset."""
  rng = np.random.default_rng(seed)
  choices = rng.integers(0, n_choices, size=(n_sessions, n_trials))
  if reward_type == "continuous":
    rewards = rng.uniform(0.0, 1.0, size=(n_sessions, n_trials))
  else:
    rewards = rng.integers(0, 2, size=(n_sessions, n_trials))

  if n_subjects is not None and n_subjects > 0:
    has_subject_index = True
    subject_ids = np.repeat(
        np.arange(n_subjects), int(np.ceil(n_sessions / n_subjects))
    )[:n_sessions]
  else:
    has_subject_index = False
    subject_ids = np.zeros(n_sessions, dtype=int)

  dictionary: dict[str, Any] = {
      "choice": np.array(choices, dtype=int),
      "reward": np.array(rewards),
      "ignore": np.zeros((n_sessions, n_trials), dtype=bool),
      "padding": np.zeros((n_sessions, n_trials), dtype=bool),
      "subject_id": subject_ids,
  }
  for field in extra_fields:
    dictionary[field] = rng.integers(0, 2, size=(n_sessions, n_trials))
  for field in shifted_extra_fields:
    dictionary[field] = rng.integers(0, 2, size=(n_sessions, n_trials))

  sig_list = [
      neuro_dataset.ArgSpec(
          name="choice", dtype="int", n_values=n_choices, should_shift=True
      ),
      neuro_dataset.ArgSpec(
          name="reward",
          dtype="float" if reward_type == "continuous" else "int",
          should_shift=True,
      ),
  ]
  for field in extra_fields:
    sig_list.append(
        neuro_dataset.ArgSpec(name=field, dtype="int", should_shift=False)
    )
  for field in shifted_extra_fields:
    sig_list.append(
        neuro_dataset.ArgSpec(name=field, dtype="int", should_shift=True)
    )

  return neuro_dataset.BehavioralChoiceDataset(
      dictionary=dictionary,
      agent_signature=tuple(sig_list),
      has_subject_index=has_subject_index,
      task_type=task_type or "two_armed_bandit",
  )


# --- Private Helpers (placed at bottom of module) ---

_insert_dummy_trial_at_start = (
    choice_prediction_dataset._insert_dummy_trial_at_start  # pylint: disable=protected-access
)


def _pad_arrays_to_match_non_axis0(
    arr0: np.ndarray, arr1: np.ndarray, pad_value: Any = -1
) -> tuple[np.ndarray, np.ndarray]:
  """Pads two arrays along non-zero axes to match their maximum shape."""
  if arr0.ndim != arr1.ndim or arr0.shape[1:] == arr1.shape[1:]:
    return arr0, arr1
  max_shape = np.maximum(arr0.shape, arr1.shape)
  pad0 = [
      (0, int(max_shape[i] - arr0.shape[i])) if i != 0 else (0, 0)
      for i in range(arr0.ndim)
  ]
  pad1 = [
      (0, int(max_shape[i] - arr1.shape[i])) if i != 0 else (0, 0)
      for i in range(arr1.ndim)
  ]
  return (
      np.pad(arr0, pad0, mode="constant", constant_values=pad_value),
      np.pad(arr1, pad1, mode="constant", constant_values=pad_value),
  )


def _array_to_json_serializable(arr: np.ndarray) -> Any:
  """Converts a NumPy array to nested lists, replacing NaN/Inf with None."""
  if np.issubdtype(arr.dtype, np.floating):
    if np.isfinite(arr).all():
      return arr.tolist()
    flat = [
        None if (np.isnan(elem) or np.isinf(elem)) else float(elem)
        for elem in arr.ravel()
    ]
    return np.array(flat, dtype=object).reshape(arr.shape).tolist()
  return arr.tolist()


def _array_from_json_serializable(data: Any, dtype_str: str) -> np.ndarray:
  """Reconstructs a NumPy array from nested lists and a saved dtype string."""
  dtype = np.dtype(dtype_str)
  if np.issubdtype(dtype, np.floating):
    try:
      return np.asarray(data, dtype=dtype)
    except (TypeError, ValueError):
      arr_obj = np.asarray(data, dtype=object)
      flat = [
          np.nan if elem is None else float(elem) for elem in arr_obj.ravel()
      ]
      return np.array(flat, dtype=dtype).reshape(arr_obj.shape)
  return np.asarray(data, dtype=dtype)


def _serialize_dictionary(dictionary: Mapping[str, Any]) -> dict[str, Any]:
  """Serializes a dataset `dictionary` into a JSON-compatible mapping."""
  arrays_out: dict[str, Any] = {}
  dtypes_out: dict[str, str] = {}
  scalar_names: list[str] | None = None
  for key, value in dictionary.items():
    if key == "scalar_names":
      scalar_names = [str(name) for name in value]
    else:
      arr = np.asarray(value)
      arrays_out[key] = _array_to_json_serializable(arr)
      dtypes_out[key] = str(arr.dtype)
  return {
      "arrays": arrays_out,
      "dtypes": dtypes_out,
      "scalar_names": scalar_names,
  }


def _deserialize_dictionary(payload: Mapping[str, Any]) -> dict[str, Any]:
  """Deserializes a dataset `dictionary` from a JSON payload."""
  arrays_in = payload["arrays"]
  dtypes_in = payload.get("dtypes", {})
  out: dict[str, Any] = {}
  for key, value in arrays_in.items():
    dtype_str = dtypes_in.get(key, "float32")
    out[key] = _array_from_json_serializable(value, dtype_str)
  if payload.get("scalar_names") is not None:
    out["scalar_names"] = [str(name) for name in payload["scalar_names"]]
  return out
