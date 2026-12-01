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

"""Static and synthetic-timeseries plotting for the parameter explorer."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from datadiver.library import diagnostics
from datadiver.library import types
from datadiver.param_explorer import transforms
from datadiver.param_explorer import unroll
import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_param_pairwise(
    params: Any,
    prog_info: Mapping[str, Any] | None,
) -> tuple[plt.Figure | None, Any]:
  """Plots pairwise parameter scatterplot grid using `seaborn.pairplot`.

  Displays only the lower triangle and univariate histograms on the diagonal
  via `corner=True, diag_kind='hist'`.

  Args:
    params: Array of shape `(n_subjects, n_params)`.
    prog_info: Metadata dict with `'param_names'` and `'param_transforms'`, or
      None for a program without metadata.

  Returns:
    `(fig, axes)` tuple, or `(None, None)` if fewer than two parameters exist.
  """
  params_arr = np.asarray(params, dtype=float)
  if params_arr.ndim != 2 or params_arr.shape[0] == 0:
    return None, None

  param_labels = prog_info.get('param_names') if prog_info else None
  if param_labels is not None:
    n_params = min(params_arr.shape[1], len(param_labels))
    params_arr = params_arr[:, :n_params]
    cols = [str(name).replace('_', '\n') for name in param_labels[:n_params]]
  else:
    n_params = params_arr.shape[1]
    cols = [rf'$\phi_{{{i}}}$' for i in range(n_params)]

  if n_params < 2:
    return None, None

  if prog_info is not None:
    params_arr = transforms.get_reparameterized_params(params_arr, prog_info)

  df_params = pd.DataFrame(params_arr, columns=cols)
  plot_kws = {'alpha': 0.75, 's': 35}
  height = max(1.8, min(2.5, 16.0 / n_params))

  g = sns.pairplot(
      df_params,
      corner=True,
      diag_kind='hist',
      height=height,
      plot_kws=plot_kws,
      diag_kws={'bins': 20, 'edgecolor': 'black', 'alpha': 0.7},
  )

  n_rows, n_cols = g.axes.shape
  for i in range(n_rows):
    for j in range(n_cols):
      ax = g.axes[i, j]
      if ax is None or not ax.get_visible():
        continue
      xlim = ax.get_xlim()
      ylim = ax.get_ylim()
      if min(xlim) < 0 < max(xlim):
        ax.axvline(0, color='grey', linestyle=':', zorder=0)
      if min(ylim) < 0 < max(ylim):
        ax.axhline(0, color='grey', linestyle=':', zorder=0)
      if i != j:
        x_low, x_high = min(xlim), max(xlim)
        y_low, y_high = min(ylim), max(ylim)
        overlap_min = max(x_low, y_low)
        overlap_max = min(x_high, y_high)
        if overlap_min < overlap_max:
          ax.plot(
              [overlap_min, overlap_max],
              [overlap_min, overlap_max],
              color='grey',
              linestyle=':',
              zorder=0,
          )
      ax.set_xlim(xlim)
      ax.set_ylim(ylim)

  return g.fig, g.axes


def plot_synthetic_timeseries_for_spec(
    model_fun: Callable[..., Any] | None,
    spec: Any,
    params: Any,
    session: Mapping[str, Any],
    prog_info: Mapping[str, Any] | None,
    state_ylim: tuple[float, float] | list[float],
    xlim: tuple[int, int] | list[int] | None = None,
    visible_states: Sequence[bool] | None = None,
    program_name: str = 'model',
) -> tuple[plt.Figure | None, tuple[plt.Axes, plt.Axes] | tuple[None, None]]:
  """Plots state trajectories and choice probabilities for one session.

  Args:
    model_fun: Compiled model callable taking `(params, agent_state, ...)`.
    spec: `BehavioralChoiceDataset` or dataset spec declaring
      `agent_signature`, `n_arms`, and optional `plot_sessdata` / `plot_kwargs`
      / `arm_labels`.
    params: 1D array of raw model parameters.
    session: Session dict mapping each input name in `spec.agent_signature` to
      a 1D array of trial values.
    prog_info: Optional metadata dict with `'state_names'`.
    state_ylim: `(ymin, ymax)` bounds for the agent state panel.
    xlim: Optional `(xmin, xmax)` trial range.
    visible_states: Optional boolean mask selecting which state trajectories to
      display.
    program_name: Label used in error messages if unrolling fails.

  Returns:
    `(fig, (ax_main, ax_logit))` or `(None, (None, None))` on failure.
  """
  if model_fun is None:
    print(f'  Model function {program_name} not found.')
    return None, (None, None)

  paddings = session.get('padding')
  if paddings is None:
    paddings = np.zeros(len(session['choice']), dtype=bool)
  arg_specs = (
      getattr(spec, 'agent_signature', None) or types.DEFAULT_AGENT_SIGNATURE
  )

  try:
    states, logits = unroll.compute_model_states(
        model_fun,
        arg_specs,
        params,
        session,
        paddings=paddings,
    )
  except Exception as e:  # pylint: disable=broad-except
    print(f'  Failed to unroll model {program_name}: {e}')
    return None, (None, None)

  if states.size == 0 or states.ndim < 2:
    return None, (None, None)

  valid_mask = ~np.asarray(paddings, dtype=bool)

  if prog_info and 'state_names' in prog_info:
    state_names = list(prog_info['state_names'][: states.shape[1]])
    if len(state_names) < states.shape[1]:
      state_names += [
          f'state_{i}' for i in range(len(state_names), states.shape[1])
      ]
  else:
    state_names = [f'state_{i}' for i in range(states.shape[1])]

  show_legend = True
  if visible_states is not None:
    states = states.copy()
    for i, is_visible in enumerate(visible_states[: states.shape[1]]):
      if not is_visible:
        states[:, i] = np.nan
        state_names[i] = '_nolegend_'
    show_legend = any(visible_states[: states.shape[1]])

  n_arms = int(getattr(spec, 'n_arms', 2))
  sess_data_dict: dict[str, Any] = {
      arg_spec.name: np.asarray(session[arg_spec.name])[valid_mask][None, :]
      for arg_spec in arg_specs
  }
  n_valid = len(sess_data_dict['choice'][0])
  sess_data_dict['padding'] = np.zeros((1, n_valid), dtype=bool)
  sess_data_dict['scalars'] = states[None, :, :]
  sess_data_dict['scalar_names'] = state_names

  fig, (ax_main, ax_logit) = plt.subplots(
      2,
      1,
      figsize=(12, 5.5),
      sharex=True,
      gridspec_kw={'height_ratios': [2.2, 1.0]},
  )

  legend_kwargs = {
      'loc': 'center left',
      'bbox_to_anchor': (1.02, 0.5),
  }
  plot_kwargs = dict(getattr(spec, 'plot_kwargs', {}) or {})
  custom_plotter = getattr(spec, 'plot_sessdata', None)
  if callable(custom_plotter):
    custom_plotter(
        sess_data_dict,
        sess_i=0,
        show_legend=show_legend,
        ax=ax_main,
        legend_kwargs=legend_kwargs,
        ylim=state_ylim,
        **plot_kwargs,
    )
  else:
    task_type = getattr(spec, 'task_type', None) or 'two_armed_bandit'
    if (
        task_type == 'two_armed_bandit'
        and 'choice_names' not in plot_kwargs
        and getattr(spec, 'choice_names', None)
    ):
      plot_kwargs['choice_names'] = tuple(spec.choice_names)
    if task_type == 'twostep':
      plot_kwargs.setdefault('smooth_scalars', False)
    diagnostics.plot_session(
        sess_data_dict,
        sess_i=0,
        task_type=task_type,
        show_legend=show_legend,
        ax=ax_main,
        legend_kwargs=legend_kwargs,
        ylim=state_ylim,
        **plot_kwargs,
    )
  # No title: the dataset heading and the session dropdown above the figure
  # already name what is being shown.
  ax_main.set_xlabel('')

  logits_arr = np.asarray(logits, dtype=float)
  if logits_arr.ndim == 1 or logits_arr.shape[1] == 1:
    p_high = np.asarray(jax.nn.sigmoid(logits_arr.reshape(-1)))
    probs = np.stack([1.0 - p_high, p_high], axis=-1)
  else:
    probs = np.asarray(jax.nn.softmax(logits_arr, axis=-1))

  if n_arms == 2:
    choice_names = plot_kwargs.get(
        'choice_names', ('Choose Right', 'Choose Left')
    )
    high_label = choice_names[0]
    ax_logit.plot(
        probs[:, 1], color='black', linewidth=1.5, label=f'P({high_label})'
    )
    ax_logit.axhline(0.5, color='grey', linestyle=':', alpha=0.7)
    ax_logit.set_ylabel(
        f'Choice Prob\n({high_label})', fontsize=18
    )
  else:
    arm_labels = getattr(spec, 'arm_labels', None) or tuple(
        f'Option {i}' for i in range(n_arms)
    )
    if n_arms == 4:
      arm_colors = [
          diagnostics.LEFT_COLOR,
          diagnostics.LEFT_COLOR2,
          diagnostics.RIGHT_COLOR,
          diagnostics.RIGHT_COLOR2,
      ]
    else:
      arm_colors = sns.color_palette('colorblind', n_arms)
    for arm_i in range(min(n_arms, probs.shape[1])):
      ax_logit.plot(
          probs[:, arm_i],
          color=arm_colors[arm_i % len(arm_colors)],
          linewidth=1.5,
          label=arm_labels[arm_i],
      )
    ax_logit.axhline(1.0 / n_arms, color='grey', linestyle=':', alpha=0.7)
    ax_logit.legend(**legend_kwargs)
    ax_logit.set_ylabel('Choice Prob', fontsize=18)

  ax_logit.set_xlim(list(xlim) if xlim is not None else [0, n_valid])
  ax_logit.set_ylim([-0.02, 1.02])
  ax_logit.set_yticks([0.0, 0.5, 1.0])
  ax_logit.set_yticklabels(['0%', '50%', '100%'])
  ax_logit.set_xlabel('Trial')
  ax_logit.grid(axis='x', linestyle=':', alpha=0.3)
  ax_logit.grid(axis='y', linestyle=':', alpha=0.2)
  fig.subplots_adjust(hspace=0.15)
  return fig, (ax_main, ax_logit)
