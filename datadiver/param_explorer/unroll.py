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

"""Trial-by-trial model unrolling for the parameter explorer.

Runs a program forward over a session and returns its state and logit
trajectories. The explorer re-runs this on every slider move, so the scan is
jitted and the model function is taken as a static argument: callers must pass
a stable, cached callable rather than a fresh `jax.jit` wrapper each time, or
every call retraces.

Which per-trial inputs a program takes, what dtype each one is, and whether
the model sees the current trial's value or the previous trial's, all come
from the `agent_signature` argument rather than being hardcoded here. That is
the same declaration `fit_programs` drives itself off, so the explorer unrolls
a program the way it was fit.
"""

from collections.abc import Callable, Mapping, Sequence
import functools
from typing import Any

from datadiver.library import dataset_utils
from datadiver.library import types
import jax
import jax.numpy as jnp
import numpy as np

# ArgSpec.dtype names a kind of value rather than a numpy dtype. Only the
# kinds the explorer's datasets use are listed; the rest ('bool',
# 'chex.Array') belong to loaders whose programs take array-valued inputs,
# which this unroll does not handle.
_SUPPORTED_DTYPES = {'int': jnp.int32, 'float': jnp.float32}


@functools.partial(jax.jit, static_argnums=(0,))
def _unroll_model_jit(
    model_fun: Callable[..., Any],
    params: jax.Array,
    aligned_inputs: Mapping[str, jax.Array],
) -> tuple[jax.Array, jax.Array]:
  """Scans a model over a session whose inputs are already trial-aligned.

  Args:
    model_fun: Model callable taking `params`, `agent_state`, and one keyword
      argument per entry in `aligned_inputs`, returning `(logits, next_state)`.
    params: 1D array of model parameters for this unroll.
    aligned_inputs: Dict mapping each input keyword to a 1D array already
      aligned so that element `k` is the value the model receives when
      predicting trial `k + 1`.

  Returns:
    states: Array of shape `(n_trials, n_states)`.
    logits: Array of shape `(n_trials, n_choices)`.
  """

  def call(state, trial_inputs):
    return model_fun(params=params, agent_state=state, **trial_inputs)

  # Query the model separately for the first predicted trial (trial 1), using
  # a 'None' state: `None` cannot be a scan carry because it has no shape or
  # dtype.
  first_inputs = {k: v[0] for k, v in aligned_inputs.items()}
  first_logits, first_states = call(None, first_inputs)
  first_flat_states = jnp.ravel(first_states).astype(float)
  first_flat_logits = jnp.ravel(first_logits).astype(float)
  # First trial (trial 0) has no previous state or logit to plot. Make NaNs
  # with the right shape.
  nan_states = jnp.full_like(first_flat_states, jnp.nan)
  nan_logits = jnp.full_like(first_flat_logits, jnp.nan)

  def step(state, trial_inputs):
    curr_logits, next_state = call(state, trial_inputs)
    return (
        next_state,
        (
            jnp.ravel(next_state).astype(float),
            jnp.ravel(curr_logits).astype(float),
        ),
    )

  # Scan over the remaining trials, accumulating states and logits.
  rest_inputs = {k: v[1:] for k, v in aligned_inputs.items()}
  _, (rest_s, rest_l) = jax.lax.scan(step, first_states, rest_inputs)
  all_states = jnp.concatenate(
      [nan_states[None, :], first_flat_states[None, :], rest_s], axis=0
  )
  all_logits = jnp.concatenate(
      [nan_logits[None, :], first_flat_logits[None, :], rest_l], axis=0
  )
  return all_states, all_logits


def compute_model_states(
    model_fun: Callable[..., Any],
    agent_signature: Sequence[types.ArgSpec],
    params: jax.Array | np.ndarray,
    inputs: Mapping[str, Any],
    paddings: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Computes state and logit trajectories for a model on one session.

  Args:
    model_fun: Model callable, as returned by a model loader's
      `resolve_model_fun`.
    agent_signature: Per-trial model inputs, in the order the model takes them,
      and how each is aligned to the predicted trial.
    params: 1D array of model parameters for this unroll.
    inputs: Mapping from input name to a 1D array of that input's value on each
      trial. Extra keys are ignored, so a whole session record can be passed.
      Must cover every input in `agent_signature`.
    paddings: Optional 1D boolean array marking padded trials. Defaults to
      treating a choice of -1 as padding.

  Returns:
    states: Array of shape `(n_valid_trials, n_states)`.
    logits: Array of shape `(n_valid_trials, n_choices)`.

  Raises:
    KeyError: If `inputs` is missing an input in `agent_signature`.
    ValueError: If `agent_signature` is empty or declares an unsupported dtype.
  """
  arg_specs = tuple(agent_signature)
  if not arg_specs:
    raise ValueError('agent_signature is empty.')

  missing = [a.name for a in arg_specs if a.name not in inputs]
  if missing:
    raise KeyError(
        f'Session is missing model inputs {missing}; agent_signature declares '
        f'{[a.name for a in arg_specs]}.'
    )
  unsupported = [a.name for a in arg_specs if a.dtype not in _SUPPORTED_DTYPES]
  if unsupported:
    raise ValueError(
        f'agent_signature declares inputs {unsupported} whose dtypes are not '
        f'among {sorted(_SUPPORTED_DTYPES)}.'
    )

  if paddings is not None:
    valid_mask = ~np.asarray(paddings, dtype=bool)
  else:
    # Every agent signature starts with choice, and -1 is its padding value.
    valid_mask = np.asarray(inputs['choice']) != -1

  valid = {a.name: np.asarray(inputs[a.name])[valid_mask] for a in arg_specs}
  n_trials = len(valid[arg_specs[0].name])
  if n_trials == 0:
    return np.empty((0, 0)), np.empty((0, 0))

  if n_trials == 1:
    aligned = {
        a.name: jnp.asarray(valid[a.name], dtype=_SUPPORTED_DTYPES[a.dtype])
        for a in arg_specs
    }
  else:
    data_dict: dict[str, Any] = {
        a.name: jnp.asarray(valid[a.name], dtype=_SUPPORTED_DTYPES[a.dtype])[
            None, :
        ]
        for a in arg_specs
    }
    data_dict['ignore'] = jnp.zeros((1, n_trials), dtype=bool)
    formatted_inputs, _ = dataset_utils.format_data_for_next_choice_prediction(
        data_dict,
        input_fields=[a.name for a in arg_specs],
        input_fields_to_shift=[a.name for a in arg_specs if not a.should_shift],
    )
    aligned = {k: jnp.asarray(v)[0] for k, v in formatted_inputs.items()}
  states, logits = _unroll_model_jit(
      model_fun,
      jnp.asarray(params),
      aligned,
  )
  return np.array(states[:n_trials]), np.array(logits[:n_trials])
