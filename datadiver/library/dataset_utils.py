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

"""Utility functions for formatting, padding, merging, and serializing datasets."""

from collections.abc import Mapping, Sequence
import dataclasses
import itertools
import json
import pathlib
from typing import Any

from datadiver.library import jax_model_fitting
from datadiver.library import types
import jax
import numpy as np


def _insert_dummy_trial_at_start(
    x: Any, dummy_val: int = -1, keep_shape: bool = True
) -> np.ndarray:
  """Inserts a dummy trial at the start of each session along axis 1."""
  arr = np.asarray(x)
  x_with_dummy = np.concatenate(
      [dummy_val * np.ones_like(arr[:, :1]), arr], axis=1
  )
  if keep_shape:
    x_with_dummy = x_with_dummy[:, :-1]
  return x_with_dummy


def format_data_for_next_choice_prediction(
    data_dict: Mapping[str, Any],
    input_fields: Sequence[str],
    *,
    input_fields_to_shift: Sequence[str] = (),
    choice_field: str = 'choice',
    add_previous_to_input_fields_name: bool = False,
    dummy_first_trial: bool = False,
    dummy_val: int = -1,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
  """Formats session arrays into trial-aligned inputs and targets.

  By default (`dummy_first_trial=False`), inputs from the previous trial are
  sliced as `[:, :-1]`, whereas `next_choice`, `ignore`, and any current-trial
  context fields in `input_fields_to_shift` (e.g. `novel_option`) are sliced as
  `[:, 1:]`.

  Args:
    data_dict: Mapping of session arrays with shape `(n_sessions, n_trials,
      ...)`. Must include `choice_field` and `'ignore'`.
    input_fields: Names of fields to include in the returned `inputs` dict.
    input_fields_to_shift: Subset of `input_fields` that represent current-trial
      observations (`should_shift=False` in `ArgSpec`) and should be aligned
      with `next_choice` (`[:, 1:]`).
    choice_field: Key for the choice array in `data_dict`.
    add_previous_to_input_fields_name: Whether to prefix previous-trial input
      keys with `'previous_'`.
    dummy_first_trial: If `True`, prepends `dummy_val` at trial 0 instead of
      slicing off trial 0.
    dummy_val: Padding value used when `dummy_first_trial=True`.

  Returns:
    A tuple `(inputs, targets)` of numpy arrays.
  """
  if choice_field in input_fields_to_shift:
    raise ValueError(
        f'{choice_field!r} must not be in input_fields_to_shift; predicting '
        'current choice from current choice leaks the target.'
    )

  if dummy_first_trial:
    keep_at_curr_trial = lambda x: _insert_dummy_trial_at_start(
        x, dummy_val=dummy_val
    )
    shift_to_next_trial = np.asarray
  else:
    keep_at_curr_trial = lambda x: np.asarray(x)[:, :-1]
    shift_to_next_trial = lambda x: np.asarray(x)[:, 1:]

  unshifted_set = set(input_fields_to_shift)
  inputs: dict[str, np.ndarray] = {}
  for k in input_fields:
    if k not in data_dict:
      raise ValueError(f'Input field {k!r} not found in data_dict.')
    if k in unshifted_set:
      inputs[k] = shift_to_next_trial(data_dict[k])
    else:
      name = f'previous_{k}' if add_previous_to_input_fields_name else k
      inputs[name] = keep_at_curr_trial(data_dict[k])

  targets = {
      'next_choice': shift_to_next_trial(data_dict[choice_field]),
      'ignore': shift_to_next_trial(
          ignore_matrix(data_dict, choice_field=choice_field)
      ),
  }
  return inputs, targets


def ignore_matrix(
    dictionary: Mapping[str, Any], choice_field: str = 'choice'
) -> np.ndarray:
  """Returns boolean ignore mask `(n_sessions, n_trials)` for `dictionary`."""
  if 'ignore' in dictionary:
    return np.asarray(dictionary['ignore'], dtype=bool)
  if 'padding' in dictionary:
    ignore = np.asarray(dictionary['padding'], dtype=bool).copy()
  else:
    ignore = np.asarray(dictionary[choice_field]) == -1
  if 'instructed' in dictionary:
    ignore = ignore | (np.asarray(dictionary['instructed']).astype(int) >= 1)
  return ignore


def padding_matrix(dictionary: Mapping[str, Any]) -> np.ndarray | None:
  """Returns boolean padding mask `(n_sessions, n_trials)`, or `None` if absent."""
  if 'padding' in dictionary:
    return np.asarray(dictionary['padding'], dtype=bool)
  if 'ignore' in dictionary:
    ignore = np.asarray(dictionary['ignore'], dtype=bool)
    if 'instructed' in dictionary:
      instructed = np.asarray(dictionary['instructed']).astype(int) >= 1
      return ignore & ~instructed
    return ignore
  return None


def get_pad_value(key: str) -> Any:
  """Returns the default padding value for a dictionary key."""
  return types.PADDING_VALUES.get(key, -1)


def pad_and_concatenate(
    arrays: Sequence[np.ndarray], axis: int = 0, pad_value: Any = -1
) -> np.ndarray:
  """Pads arrays to match along non-concatenation axes and concatenates them."""
  if not arrays:
    raise ValueError('arrays must not be empty.')
  np_arrays = [np.asarray(a) for a in arrays]
  max_shape = np.max([arr.shape for arr in np_arrays], axis=0)
  padded = []
  for arr in np_arrays:
    pad_width = [
        (0, int(max_shape[i] - arr.shape[i])) if i != axis else (0, 0)
        for i in range(len(arr.shape))
    ]
    padded.append(
        np.pad(arr, pad_width, mode='constant', constant_values=pad_value)
    )
  return np.concatenate(padded, axis=axis)


def with_subject_id(
    dataset: types.NeuroDataset, subject_id: int
) -> types.NeuroDataset:
  """Returns a copy of `dataset` with every session labeled as `subject_id`.

  Sets `NeuroSession.subject_id` on each session, writes a `'subject_id'`
  array of shape `(n_sessions,)` into the dictionary (overwriting any existing
  one), and marks the result as `has_subject_index=True`.

  Args:
    dataset: Dataset whose sessions all belong to one subject.
    subject_id: Integer subject label to assign.

  Returns:
    A new `NeuroDataset`; the input is not modified.
  """
  subject_id = int(subject_id)
  n_sess = (
      np.asarray(dataset.dictionary['choice']).shape[0]
      if 'choice' in dataset.dictionary
      else len(dataset.sessions)
  )
  return dataclasses.replace(
      dataset,
      sessions=[
          dataclasses.replace(sess, subject_id=subject_id)
          for sess in dataset.sessions
      ],
      dictionary={
          **dataset.dictionary,
          'subject_id': np.full(n_sess, subject_id, dtype=np.int32),
      },
      has_subject_index=True,
  )


def merge_datasets(
    datasets: Sequence[types.NeuroDataset],
) -> types.NeuroDataset:
  """Concatenates `NeuroDataset` objects along the session axis.

  Subject labels are taken from the inputs as-is. To assign subject IDs while
  merging, label each dataset first with `with_subject_id`.

  Args:
    datasets: Datasets to merge. All must share the same dictionary keys.
      `agent_signature` and `task_type` are taken from the first dataset.

  Returns:
    A merged `NeuroDataset` whose `has_subject_index` is `True` if any input
    has a subject index.
  """
  dataset_list = list(datasets)
  sessions: list[types.NeuroSession] = []
  dicts_to_merge: list[dict[str, Any]] = []
  agent_signature: tuple[types.ArgSpec, ...] = ()
  task_type: types.TaskType | None = None
  if dataset_list:
    agent_signature = dataset_list[0].agent_signature
    task_type = dataset_list[0].task_type
  for ds in dataset_list:
    sessions.extend(ds.sessions)
    dicts_to_merge.append(dict(ds.dictionary))
  has_subject_index = any(ds.has_subject_index for ds in dataset_list)

  merged_dictionary: dict[str, Any] = {}
  if dicts_to_merge:
    first_keys = set(dicts_to_merge[0].keys())
    if not all(set(d.keys()) == first_keys for d in dicts_to_merge):
      raise ValueError('All datasets must have the same dictionary keys.')
    for key in dicts_to_merge[0]:
      if key == 'scalar_names':
        merged_dictionary[key] = list(dicts_to_merge[0][key])
      else:
        merged_dictionary[key] = pad_and_concatenate(
            [np.asarray(d[key]) for d in dicts_to_merge],
            axis=0,
            pad_value=get_pad_value(key),
        )
  return types.NeuroDataset(
      sessions=sessions,
      dictionary=merged_dictionary,
      agent_signature=agent_signature,
      has_subject_index=has_subject_index,
      task_type=task_type,
  )


_SENTINEL = object()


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


def zipper_merge_datasets(
    dataset0: types.NeuroDataset, dataset1: types.NeuroDataset
) -> types.NeuroDataset:
  """Merges two `NeuroDataset` objects in alternating session order."""
  sessions = zipper_merge_lists(dataset0.sessions, dataset1.sessions)
  dictionary: dict[str, Any] = {}
  for key in dataset0.dictionary.keys():
    if key == 'scalar_names':
      dictionary[key] = list(dataset0.dictionary[key])
    else:
      dictionary[key] = pad_and_concatenate(
          zipper_merge_lists(
              [
                  np.expand_dims(row, axis=0)
                  for row in dataset0.dictionary[key]
              ],
              [
                  np.expand_dims(row, axis=0)
                  for row in dataset1.dictionary[key]
              ],
          ),
          axis=0,
          pad_value=get_pad_value(key),
      )
  return types.NeuroDataset(
      sessions=sessions,
      dictionary=dictionary,
      agent_signature=dataset0.agent_signature,
      has_subject_index=dataset0.has_subject_index,
      task_type=dataset0.task_type,
  )


def build_sessions_from_dictionary(
    dictionary: Mapping[str, Any],
    task_type: types.TaskType | None = None,
    *,
    trial_class: type[types.BanditTrial] | None = None,
    include_padded_trials: bool = False,
) -> list[types.NeuroSession]:
  """Reconstructs `NeuroSession` objects from a session dictionary."""
  choices = np.asarray(dictionary['choice'])
  rewards = np.asarray(dictionary['reward'])
  n_sessions, n_trials = choices.shape
  ignores = (
      np.asarray(dictionary['ignore'], dtype=bool)
      if 'ignore' in dictionary
      else np.zeros_like(choices, dtype=bool)
  )
  has_padding = 'padding' in dictionary
  paddings = (
      np.asarray(dictionary['padding'], dtype=bool)
      if has_padding
      else (choices == -1)
  )
  instructed = (
      np.asarray(dictionary['instructed'], dtype=bool)
      if 'instructed' in dictionary
      else np.zeros_like(choices, dtype=bool)
  )
  scalars = (
      np.asarray(dictionary['scalars'])
      if 'scalars' in dictionary
      else None
  )
  scalar_names = (
      [str(s) for s in dictionary['scalar_names']]
      if 'scalar_names' in dictionary
      else None
  )
  novel_options = (
      np.asarray(dictionary['novel_option'])
      if 'novel_option' in dictionary
      else None
  )
  outcomes = (
      np.asarray(dictionary['outcome'])
      if 'outcome' in dictionary
      else None
  )
  stimuli = (
      np.asarray(dictionary['stimulus'])
      if 'stimulus' in dictionary
      else None
  )
  subject_ids = (
      np.asarray(dictionary['subject_id'], dtype=int).reshape(-1)
      if 'subject_id' in dictionary
      else None
  )

  resolved_cls = trial_class
  if resolved_cls is None:
    if task_type == 'novelty_bandit':
      resolved_cls = types.BanditTrialWithNovelOption
    elif task_type == 'twostep':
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
          stim_val = 0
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


def dataset_from_dictionary(
    dictionary: Mapping[str, Any],
    agent_signature: Sequence[types.ArgSpec] | None = None,
    *,
    task_type: types.TaskType | None = None,
    has_subject_index: bool | None = None,
    trial_class: type[types.BanditTrial] | None = None,
    include_padded_trials: bool = False,
) -> types.NeuroDataset:
  """Constructs a complete `NeuroDataset` from a feature dictionary."""
  resolved_task_type: types.TaskType | None = task_type
  resolved_sig_raw = agent_signature
  clean_dict: dict[str, Any] = {}
  for k, v in dictionary.items():
    if k == 'task_type':
      if resolved_task_type is None and v is not None:
        resolved_task_type = types.to_task_type(v)
    elif k == 'agent_signature':
      if resolved_sig_raw is None and v is not None:
        resolved_sig_raw = [
            types.ArgSpec.from_dict(a) if isinstance(a, Mapping) else a
            for a in v
        ]
    elif k == 'scalar_names':
      clean_dict[k] = [str(s) for s in v]
    else:
      clean_dict[k] = np.asarray(v)
  if 'padding' not in clean_dict:
    clean_dict['padding'] = clean_dict['choice'] == -1
  if 'ignore' not in clean_dict:
    clean_dict['ignore'] = ignore_matrix(clean_dict)

  sig = tuple(resolved_sig_raw) if resolved_sig_raw is not None else ()
  if has_subject_index is None:
    has_subject_index = 'subject_id' in clean_dict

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


def _array_to_json_serializable(arr: np.ndarray) -> Any:
  """Converts a numpy array to nested lists, replacing NaN/Inf with None."""
  if np.issubdtype(arr.dtype, np.floating):
    if np.isfinite(arr).all():
      return arr.tolist()
    flat = [
        None if (np.isnan(x) or np.isinf(x)) else float(x)
        for x in arr.ravel()
    ]
    return np.array(flat, dtype=object).reshape(arr.shape).tolist()
  return arr.tolist()


def _array_from_json_serializable(data: Any, dtype_str: str) -> np.ndarray:
  """Reconstructs a numpy array from nested lists and a saved dtype string."""
  dtype = np.dtype(dtype_str)
  if np.issubdtype(dtype, np.floating):
    try:
      return np.asarray(data, dtype=dtype)
    except (TypeError, ValueError):
      arr_obj = np.asarray(data, dtype=object)
      flat = [np.nan if x is None else float(x) for x in arr_obj.ravel()]
      return np.array(flat, dtype=dtype).reshape(arr_obj.shape)
  return np.asarray(data, dtype=dtype)


def _serialize_dictionary(dictionary: Mapping[str, Any]) -> dict[str, Any]:
  """Serializes a `NeuroDataset.dictionary` into a JSON-compatible dict."""
  arrays_out: dict[str, Any] = {}
  dtypes_out: dict[str, str] = {}
  scalar_names: list[str] | None = None
  for k, v in dictionary.items():
    if k == 'scalar_names':
      scalar_names = [str(s) for s in v]
    else:
      arr = np.asarray(v)
      arrays_out[k] = _array_to_json_serializable(arr)
      dtypes_out[k] = str(arr.dtype)
  return {
      'arrays': arrays_out,
      'dtypes': dtypes_out,
      'scalar_names': scalar_names,
  }


def _deserialize_dictionary(payload: Mapping[str, Any]) -> dict[str, Any]:
  """Deserializes a `NeuroDataset.dictionary` from a JSON payload."""
  arrays_in = payload['arrays']
  dtypes_in = payload.get('dtypes', {})
  out: dict[str, Any] = {}
  for k, v in arrays_in.items():
    dtype_str = dtypes_in.get(k, 'float32')
    out[k] = _array_from_json_serializable(v, dtype_str)
  if payload.get('scalar_names') is not None:
    out['scalar_names'] = [str(s) for s in payload['scalar_names']]
  return out


def save_dataset_json(
    dataset: types.NeuroDataset, path: str | pathlib.Path
) -> None:
  """Saves a `NeuroDataset` to a standardized JSON file."""
  if not dataset.task_type:
    raise ValueError(
        'dataset.task_type must be explicitly set before saving to JSON.'
    )
  if not dataset.agent_signature:
    raise ValueError(
        'dataset.agent_signature must be explicitly set before saving to JSON.'
    )
  payload: dict[str, Any] = {
      'schema_version': '1.0',
      'task_type': dataset.task_type,
      'agent_signature': [a.to_dict() for a in dataset.agent_signature],
      'has_subject_index': dataset.has_subject_index,
      **_serialize_dictionary(dataset.dictionary),
  }
  text = json.dumps(payload, allow_nan=False)
  path_obj = pathlib.Path(path)
  path_obj.parent.mkdir(parents=True, exist_ok=True)
  path_obj.write_text(text, encoding='utf-8')


def load_dataset_json(path: str | pathlib.Path) -> types.NeuroDataset:
  """Loads a `NeuroDataset` from a standardized JSON file."""
  text = pathlib.Path(path).read_text(encoding='utf-8')
  payload = json.loads(text)
  task_type = payload.get('task_type')
  if not task_type:
    raise ValueError(
        f'Dataset JSON {path} is missing required "task_type" field.'
    )
  sig_raw = payload.get('agent_signature')
  if not sig_raw:
    raise ValueError(
        f'Dataset JSON {path} is missing required "agent_signature" field.'
    )
  agent_signature = tuple(types.ArgSpec.from_dict(a) for a in sig_raw)
  has_subject_index = bool(payload.get('has_subject_index', False))
  dictionary = _deserialize_dictionary(payload)
  return dataset_from_dictionary(
      dictionary,
      agent_signature=agent_signature,
      task_type=types.to_task_type(task_type),
      has_subject_index=has_subject_index,
  )


def fit_dataset_subjects(
    dataset: types.NeuroDataset,
    agent_fun: jax_model_fitting.ChoicePredictionAgentFunction,
    *,
    n_params: int = 10,
    subject_ids: Sequence[int] | None = None,
    seed: int = 0,
    verbose: bool = False,
    **fit_kwargs: Any,
) -> dict[str, Any]:
  """Fits `agent_fun` to each subject in `dataset` and returns fitted parameters.

  Args:
    dataset: A `NeuroDataset` containing one or more subjects.
    agent_fun: Choice prediction model callable.
    n_params: Length of the parameter vector to optimize.
    subject_ids: Optional subset of subject IDs to fit. If `None` and
      `dataset.has_subject_index` is `False` (e.g. pooled session-per-subject
      datasets), fits a single shared parameter vector across `dataset`.
    seed: Base random seed.
    verbose: Whether to print optimizer progress.
    **fit_kwargs: Additional keyword arguments forwarded to
      `jax_model_fitting.fit_choice_prediction_model`. `expected_output_shape`
      defaults to `(dataset.n_arms,)`; pass `None` to disable the shape check.

  Returns:
    Dictionary with keys:
      - `'params_by_subject'`: `np.ndarray` of shape `(n_subjects, n_params)`.
      - `'nll_by_subject'`: `np.ndarray` of shape `(n_subjects,)`.
      - `'normalized_likelihood_by_subject'`: `np.ndarray` of shape
        `(n_subjects,)`.
      - `'subject_ids'`: tuple of fitted subject IDs.

  Raises:
    ValueError: If there are no subjects to fit.
  """
  expected_shape = fit_kwargs.pop('expected_output_shape', (dataset.n_arms,))
  pooled = not dataset.has_subject_index and subject_ids is None
  if pooled:
    target_ids: tuple[int, ...] = (0,)
  elif subject_ids is not None:
    target_ids = tuple(int(sid) for sid in subject_ids)
  else:
    target_ids = tuple(int(sid) for sid in dataset.subject_ids)
  if not target_ids:
    raise ValueError(
        'No subjects to fit: `subject_ids` is empty or the dataset has no '
        'subject IDs.'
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
    n_trials_total = int(
        np.sum(np.logical_not(np.asarray(cp_ds.next_ignore)))
    )
    norm_ll = (
        float(np.exp(-float(nll) / n_trials_total))
        if n_trials_total > 0
        else np.nan
    )
    params_list.append(np.asarray(params))
    nll_list.append(float(nll))
    norm_ll_list.append(norm_ll)

  return {
      'params_by_subject': np.stack(params_list, axis=0),
      'nll_by_subject': np.array(nll_list, dtype=float),
      'normalized_likelihood_by_subject': np.array(norm_ll_list, dtype=float),
      'subject_ids': target_ids,
  }
