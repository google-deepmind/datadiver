# Copyright 2026 The datadiver Authors.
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
import itertools
import json
import pathlib
from typing import Any, Literal, TypeVar, cast

from datadiver.library import choice_prediction_dataset
from datadiver.library import jax_model_fitting
from datadiver.library import neuro_dataset
from datadiver.library import types
import jax
import numpy as np

# Preserves the concrete dataset subtype (NeuroDataset vs
# BehavioralChoiceDataset) across generic transforms like with_subject_id,
# zipper_merge_datasets, and merge_datasets.
# Temporary union with legacy types.NeuroDataset while callers migrate; narrowed
# to neuro_dataset.NeuroDataset once types.NeuroDataset is removed.
_DatasetT = TypeVar(
    "_DatasetT", bound=neuro_dataset.NeuroDataset | types.NeuroDataset
)
_SENTINEL = object()

ignore_matrix = choice_prediction_dataset.ignore_matrix
format_data_for_next_choice_prediction = (
    choice_prediction_dataset.format_data_for_next_choice_prediction
)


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


def pad_and_concatenate(
    arrays: Sequence[np.ndarray], axis: int = 0, pad_value: Any = -1
) -> np.ndarray:
  """Pads arrays to match along non-concatenation axes and concatenates them."""
  if not arrays:
    raise ValueError("arrays must not be empty.")
  np_arrays = [np.asarray(arr) for arr in arrays]
  max_shape = np.max([arr.shape for arr in np_arrays], axis=0)
  padded = []
  for arr in np_arrays:
    pad_width = [
        (0, int(max_shape[i] - arr.shape[i])) if i != axis else (0, 0)
        for i in range(len(arr.shape))
    ]
    padded.append(
        np.pad(arr, pad_width, mode="constant", constant_values=pad_value)
    )
  return np.concatenate(padded, axis=axis)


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
  # Temporary branch for legacy types.NeuroDataset; removed once callers
  # migrate to neuro_dataset.NeuroDataset.
  if isinstance(dataset, types.NeuroDataset):
    n_sess = (
        np.asarray(dataset.dictionary["choice"]).shape[0]
        if "choice" in dataset.dictionary
        else len(dataset.sessions)
    )
    return cast(
        _DatasetT,
        dataclasses.replace(
            dataset,
            sessions=[
                dataclasses.replace(session, subject_id=subject_id)
                for session in dataset.sessions
            ],
            dictionary={
                **dataset.dictionary,
                "subject_id": np.full(n_sess, subject_id, dtype=int),
            },
            has_subject_index=True,
        ),
    )
  n_sess = dataset.n_sessions
  new_dict = {
      **dataset.dictionary,
      "subject_id": np.full(n_sess, subject_id, dtype=int),
  }
  kwargs: dict[str, Any] = {
      "dictionary": new_dict,
      "has_subject_index": True,
      "task_type": dataset.task_type,
  }
  if isinstance(dataset, neuro_dataset.BehavioralChoiceDataset):
    kwargs["agent_signature"] = dataset.agent_signature
  return type(dataset)(**kwargs)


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
  # Temporary branch for legacy types.NeuroDataset; removed once callers
  # migrate to neuro_dataset.NeuroDataset.
  if isinstance(dataset0, types.NeuroDataset) and isinstance(
      dataset1, types.NeuroDataset
  ):
    sig = (
        tuple(agent_signature)
        if agent_signature is not None
        else dataset0.agent_signature
    )
    return cast(
        _DatasetT,
        types.NeuroDataset(
            sessions=zipper_merge_lists(dataset0.sessions, dataset1.sessions),
            dictionary=merged_dict,
            agent_signature=sig,
            has_subject_index=has_subj,
            task_type=task,
        ),
    )

  is_choice = (
      "choice" in merged_dict
      or isinstance(dataset0, neuro_dataset.BehavioralChoiceDataset)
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
  if len(datasets) == 1:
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
  # Temporary branch for legacy types.NeuroDataset; removed once callers
  # migrate to neuro_dataset.NeuroDataset.
  if all(isinstance(ds, types.NeuroDataset) for ds in datasets):
    legacy_datasets = cast(Sequence[types.NeuroDataset], datasets)
    sessions: list[types.NeuroSession] = []
    for ds in legacy_datasets:
      sessions.extend(ds.sessions)
    sig = (
        tuple(agent_signature)
        if agent_signature is not None
        else legacy_datasets[0].agent_signature
    )
    return cast(
        _DatasetT,
        types.NeuroDataset(
            sessions=sessions,
            dictionary=merged_dict,
            agent_signature=sig,
            has_subject_index=has_subj,
            task_type=task,
        ),
    )

  is_choice = (
      "choice" in merged_dict
      or any(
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


# Temporary union accepting legacy types.NeuroDataset during caller migration;
# narrowed to BehavioralChoiceDataset once types.NeuroDataset is removed.
def save_dataset_json(
    dataset: neuro_dataset.BehavioralChoiceDataset | types.NeuroDataset,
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


# Temporary Any return annotation while param_explorer/app.py still annotates
# legacy types.NeuroDataset; narrowed to BehavioralChoiceDataset once callers
# migrate in the follow-up CL.
def load_dataset_json(
    path: str | pathlib.Path,
) -> Any:
  """Loads a `BehavioralChoiceDataset` from a standardized JSON file."""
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


# Temporary union accepting legacy types.NeuroDataset during caller migration;
# narrowed to BehavioralChoiceDataset once types.NeuroDataset is removed.
def fit_dataset_subjects(
    dataset: neuro_dataset.BehavioralChoiceDataset | types.NeuroDataset,
    agent_fun: jax_model_fitting.ChoicePredictionAgentFunction,
    *,
    n_params: int = 10,
    subject_ids: Sequence[int] | None = None,
    seed: int = 0,
    verbose: bool = False,
    **fit_kwargs: Any,
) -> dict[str, Any]:
  """Fits an agent function per subject across sessions."""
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

  params_list: list[np.ndarray] = []
  nll_list: list[float] = []
  norm_ll_list: list[float] = []

  for idx, sid in enumerate(target_ids):
    subj_ds = dataset if pooled else dataset.get_subject(sid)
    cp_ds = subj_ds.to_choice_prediction_dataset()
    params, nll = jax_model_fitting.fit_choice_prediction_model(
        agent_fun=agent_fun,
        dataset=cp_ds,
        rng=jax.random.PRNGKey(seed + idx),
        n_params=n_params,
        expected_output_shape=expected_shape,
        verbose=verbose,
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


# --- Backward-Compatibility Helpers ---
# Temporary legacy helper kept while callers migrate to PADDING_VALUES; removed
# once synthetic_data and external callers switch to PADDING_VALUES directly.
def get_pad_value(key: str) -> Any:
  """Returns the default padding value for a dictionary key."""
  return neuro_dataset.PADDING_VALUES.get(key, -1)


# Temporary legacy helper kept while callers migrate off NeuroSession; removed
# once legacy session classes are deleted.
def build_sessions_from_dictionary(
    dictionary: Mapping[str, Any],
    task_type: types.TaskType | None = None,
    *,
    trial_class: type[types.BanditTrial] | None = None,
    include_padded_trials: bool = False,
) -> list[types.NeuroSession]:
  """Reconstructs `NeuroSession` objects from a session dictionary."""
  choices = np.asarray(dictionary["choice"])
  rewards = np.asarray(dictionary["reward"])
  n_sessions, n_trials = choices.shape
  ignores = (
      np.asarray(dictionary["ignore"], dtype=bool)
      if "ignore" in dictionary
      else np.zeros_like(choices, dtype=bool)
  )
  paddings = (
      np.asarray(dictionary["padding"], dtype=bool)
      if "padding" in dictionary
      else (choices == -1)
  )
  instructed = (
      np.asarray(dictionary["instructed"], dtype=bool)
      if "instructed" in dictionary
      else np.zeros_like(choices, dtype=bool)
  )
  scalars = (
      np.asarray(dictionary["scalars"]) if "scalars" in dictionary else None
  )
  scalar_names = (
      [str(name) for name in dictionary["scalar_names"]]
      if "scalar_names" in dictionary
      else None
  )
  novel_options = (
      np.asarray(dictionary["novel_option"])
      if "novel_option" in dictionary
      else None
  )
  outcomes = (
      np.asarray(dictionary["outcome"]) if "outcome" in dictionary else None
  )
  stimuli = (
      np.asarray(dictionary["stimulus"]) if "stimulus" in dictionary else None
  )
  subject_ids = (
      np.asarray(dictionary["subject_id"], dtype=int).reshape(-1)
      if "subject_id" in dictionary
      else None
  )

  resolved_cls = trial_class
  if resolved_cls is None:
    if task_type == "novelty_bandit":
      resolved_cls = types.BanditTrialWithNovelOption
    elif task_type == "twostep":
      resolved_cls = types.TwoStepTrial
    else:
      resolved_cls = types.BanditTrial

  reward_is_int = bool(np.issubdtype(rewards.dtype, np.integer))
  stimulus_is_int = (
      bool(np.issubdtype(stimuli.dtype, np.integer))
      if stimuli is not None
      else True
  )
  is_novel = issubclass(resolved_cls, types.BanditTrialWithNovelOption)
  is_twostep = issubclass(resolved_cls, types.TwoStepTrial)
  is_stimulus = issubclass(resolved_cls, types.BanditTrialWithStimulus)
  cls_ctor: Any = resolved_cls

  sessions: list[types.NeuroSession] = []
  for i in range(n_sessions):
    trials: list[types.NeuroTimestep] = []
    for j in range(n_trials):
      if not include_padded_trials and bool(paddings[i, j]):
        continue
      trial_scalars = scalars[i, j] if scalars is not None else None
      common_kwargs = dict(
          choice=int(choices[i, j]),
          reward=int(rewards[i, j]) if reward_is_int else float(rewards[i, j]),
          instructed=bool(instructed[i, j]),
          ignore=bool(ignores[i, j]),
          scalars=trial_scalars,
          scalar_names=scalar_names,
          padding=bool(paddings[i, j]),
      )
      if is_novel:
        trials.append(
            cls_ctor(
                novel_option=(
                    int(novel_options[i, j]) if novel_options is not None else 0
                ),
                **common_kwargs,
            )
        )
      elif is_twostep:
        trials.append(
            cls_ctor(
                outcome=int(outcomes[i, j]) if outcomes is not None else 0,
                **common_kwargs,
            )
        )
      elif is_stimulus:
        if stimuli is None:
          stim_val: int | float = 0
        elif stimulus_is_int:
          stim_val = int(stimuli[i, j])
        else:
          stim_val = float(stimuli[i, j])
        trials.append(cls_ctor(stimulus=stim_val, **common_kwargs))
      else:
        trials.append(cls_ctor(**common_kwargs))
    sid = int(subject_ids[i]) if subject_ids is not None else None
    sessions.append(types.NeuroSession(trials=trials, subject_id=sid))
  return sessions


# Temporary legacy factory kept while callers migrate to
# BehavioralChoiceDataset.from_dictionary; removed once caller migration
# completes.
def dataset_from_dictionary(
    dictionary: Mapping[str, Any],
    agent_signature: Sequence[types.ArgSpec] | None = None,
    *,
    task_type: types.TaskType | None = None,
    has_subject_index: bool | None = None,
    trial_class: type[types.BanditTrial] | None = None,
    include_padded_trials: bool = False,
) -> types.NeuroDataset:
  """Constructs a legacy `types.NeuroDataset` from a feature dictionary."""
  resolved_task_type: types.TaskType | None = task_type
  resolved_sig_raw = agent_signature
  clean_dict: dict[str, Any] = {}
  for key, value in dictionary.items():
    if key == "task_type":
      if resolved_task_type is None and value is not None:
        resolved_task_type = types.to_task_type(value)
    elif key == "agent_signature":
      if resolved_sig_raw is None and value is not None:
        resolved_sig_raw = [
            types.ArgSpec.from_dict(spec) if isinstance(spec, Mapping) else spec
            for spec in value
        ]
    elif key == "scalar_names":
      clean_dict[key] = [str(name) for name in value]
    else:
      clean_dict[key] = np.asarray(value)
  if "padding" not in clean_dict:
    clean_dict["padding"] = clean_dict["choice"] == -1
  if "ignore" not in clean_dict:
    clean_dict["ignore"] = ignore_matrix(clean_dict)

  sig = tuple(resolved_sig_raw) if resolved_sig_raw is not None else ()
  if has_subject_index is None:
    has_subject_index = "subject_id" in clean_dict

  sessions = build_sessions_from_dictionary(
      clean_dict,
      task_type=resolved_task_type,
      trial_class=trial_class,
      include_padded_trials=include_padded_trials,
  )
  return types.NeuroDataset(
      sessions=sessions,
      dictionary=clean_dict,
      agent_signature=sig,
      has_subject_index=bool(has_subject_index),
      task_type=resolved_task_type,
  )
