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

r"""Example evaluation harness for a binary two-armed bandit task."""

# pylint: disable=line-too-long,unused-variable,unused-argument,unused-import,g-bad-todo

import inspect
import os

import chex
from datadiver.library import code_metrics
from datadiver.library import dataset_utils
from datadiver.library import jax_model_fitting as dd_fitting
import jax
import jax.numpy as jnp
import numpy as np


# DD_SCORE_FUNCTION
def score_function(subject_id: int) -> dict[str, float]:
  """Computes normalized likelihood of a dataset given a model.

  Loads a standardized BehavioralChoiceDataset JSON file from
  `COGNITIVE_DATASET_PATH` (created with `dataset_utils.save_dataset_json`)
  and runs twofold cross-validation across even and odd sessions.

  Args:
    subject_id: Subject index within the dataset.

  Returns:
    Dictionary containing normalized likelihood under `"score"`, in `[0, 1]`.
  """
  dataset_path = os.environ['COGNITIVE_DATASET_PATH']
  choice_dataset = dataset_utils.load_dataset_json(
      dataset_path, subject_i=subject_id
  )
  n_params = max(1, code_metrics.get_n_params_used(inspect.getsource(agent)))

  normalized_likelihood, _ = (
      dd_fitting.choice_prediction_twofold_crossvalidation(
          agent_fun=agent,
          dataset=choice_dataset,
          n_params=n_params,
          expected_output_shape=(2,),
      )
  )
  score = (
      round(normalized_likelihood, 6)
      if normalized_likelihood is not None
      else 0.0
  )
  return {'score': score}


# EVOLVE-BLOCK-START
# DD_AGENT_FUNCTION
def agent(
    params: chex.Array,
    choice: int,
    reward: int,
    agent_state: chex.Array | None,
) -> tuple[chex.Array, chex.Array]:
  """Example cognitive model for a binary two-armed bandit task.

  Args:
    params: Model parameters fit separately for each subject.
    choice: Previous choice (0 or 1).
    reward: Previous reward (0 or 1).
    agent_state: Previous state of the agent, or None on trial 0.

  Returns:
    choice_logits: Vector of shape (2,) with log-odds for options 0 and 1 on
      the next trial.
    agent_state: Updated state of the agent after observing choice and reward.
  """
  # Do not remove comments or TODOs from this program.

  # TODO: Initialize agent state. NOLINT
  if agent_state is None:
    agent_state = jnp.zeros((3,))

  # TODO: Define all parameters. NOLINT
  # Each parameter assignment should be a single line.
  # Change the names of the parameters to be descriptive.
  # Include comments describing the parameter transformation, if applicable.
  param0 = params[0]  # Placeholder parameter definition.
  param1 = 1 / (
      1 + jnp.exp(-params[1])
  )  # Placeholder parameter definition with logistic function.

  # TODO: Update agent_state. NOLINT
  # Do not update more than one element at a time.
  # Each component of the agent state update should be a single line.
  # Include comments describing the computation in each line.
  #  agent_state[i] = ...

  # TODO: Compute choice_logits. NOLINT
  # Each component of the choice logit computation should be a single line.
  # Include comments describing the computation in each line.
  choice_logits = jnp.array([0.0, 0.0])

  return choice_logits, agent_state
  # EVOLVE-BLOCK-END
