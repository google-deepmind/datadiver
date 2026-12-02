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

"""Session visualization and behavioral diagnostic plots for datadiver."""

import collections
from collections.abc import Mapping, Sequence
from typing import Any, Literal, get_args
import warnings

import chex
from datadiver.library import neuro_dataset
from datadiver.library import types
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from scipy import special
import seaborn as sns
import statsmodels.formula.api as smf


LEFT_COLOR = 'rebeccapurple'
LEFT_COLOR2 = 'darkmagenta'
RIGHT_COLOR = 'darkorange'
RIGHT_COLOR2 = 'darkgoldenrod'
REWARD_COLOR = '#006837'
OMISSION_COLOR = '#a50026'

_SMALL_FONT = 15
_MEDIUM_FONT = 18


def _extract_dictionary(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
) -> Mapping[str, Any]:
  """Extracts the feature dictionary from a `NeuroDataset` or mapping."""
  if isinstance(data_or_dict, neuro_dataset.NeuroDataset):
    return data_or_dict.dictionary
  if isinstance(data_or_dict, Mapping):
    return data_or_dict
  raise ValueError(f'Unsupported dataset type: {type(data_or_dict)}')


def _scalar_range(scalars: chex.Array) -> tuple[float, float]:
  """Computes NaN-safe `(ymin, ymax)` bounds, defaulting to `(0, 1)`."""
  arr = np.asarray(scalars)
  if arr.size > 0 and not np.all(np.isnan(arr)):
    return float(np.nanmin(arr)), float(np.nanmax(arr))
  return 0.0, 1.0


def _prune_yticks(
    ax: plt.Axes, y_axis_min: float, y_axis_max: float
) -> None:
  """Removes y-axis ticks that fall outside `[y_axis_min, y_axis_max]`."""
  current_ticks = ax.get_yticks()
  valid_ticks = [
      t
      for t in current_ticks
      if y_axis_min - 1e-6 <= t <= y_axis_max + 1e-6
  ]
  if not valid_ticks:
    valid_ticks = [y_axis_min, y_axis_max]
  ax.set_yticks(valid_ticks)


def _finalize_session_axes(
    ax: plt.Axes,
    *,
    n_trials: int,
    ymin: float,
    ymax: float,
    ylim: tuple[float, float] | None,
    ylabel: str,
    ylabel_x: float = -0.12,
    prob_ticks: Sequence[float] = (0.0, 0.5, 1.0),
    prob_labels: Sequence[str] = ('0%', '50%', '100%'),
    prob_ylim: tuple[float, float] | None = None,
    top_tick_y: float | None = None,
) -> None:
  """Formats labels, ticks, limits, and spines for a session plot."""
  ax.set_xlabel('Trial')
  ax.set_xlim([0, max(n_trials, 1)])
  ax.text(
      ylabel_x,
      (ymin + ymax) / 2,
      ylabel,
      ha='center',
      va='center',
      fontsize=_MEDIUM_FONT,
      rotation='vertical',
      multialignment='center',
      transform=ax.get_yaxis_transform(),
  )
  y_axis_min = ymin if ylim is not None else min(0.0, ymin)
  y_axis_max = ymax
  y_span = (ymax - ymin) if ymax > ymin else 1.0
  if ylabel == 'Reward\nProbability':
    ax.set_yticks(list(prob_ticks), list(prob_labels))
    if prob_ylim is not None:
      ax.set_ylim(prob_ylim)
  else:
    if top_tick_y is not None:
      bounds = [y_axis_min - 0.05 * y_span, top_tick_y + 0.15 * y_span]
      ax.set_ylim(bounds)
      _prune_yticks(ax, y_axis_min, y_axis_max)
      ax.set_ylim(bounds)
    else:
      _prune_yticks(ax, y_axis_min, y_axis_max)
  ax.spines['top'].set_visible(False)
  ax.spines['right'].set_visible(False)
  ax.spines['left'].set_visible(False)
  ax.plot((0, 0), (y_axis_min, y_axis_max), c='k')


def _plot_session_scalars(
    ax: plt.Axes,
    scalars: np.ndarray,
    scalar_names: Sequence[str],
    scalar_colors: Sequence[Any],
    *,
    smooth_scalars: bool = False,
    lw: float | None = None,
    show_legend: bool = False,
    legend_kwargs: Mapping[str, Any] | None = None,
) -> None:
  """Plots per-trial scalar traces and optional legend on `ax`."""
  plot_kwargs = {'lw': lw} if lw is not None else {}
  for scalar_i, scalar_name in enumerate(scalar_names):
    if smooth_scalars:
      s = pd.Series(scalars[:, scalar_i])
      trace = s.rolling(window=3, center=True).mean().fillna(s).to_numpy()
    else:
      trace = scalars[:, scalar_i]
    ax.plot(
        trace,
        color=scalar_colors[scalar_i % len(scalar_colors)],
        label=scalar_name,
        **plot_kwargs,
    )
  if show_legend and scalar_names:
    ax.legend(**(dict(legend_kwargs) if legend_kwargs is not None else {}))


def _get_ignore(dataset_dict: Mapping[str, Any]) -> np.ndarray:
  """Returns boolean ignore mask `(n_sessions, n_trials)` for `dataset_dict`."""
  if 'ignore' in dataset_dict:
    return np.asarray(dataset_dict['ignore'], dtype=bool)
  if 'padding' in dataset_dict:
    padding = np.asarray(dataset_dict['padding'], dtype=bool)
    if 'instructed' in dataset_dict:
      return np.logical_or(
          padding, np.asarray(dataset_dict['instructed'], dtype=bool)
      )
    return padding
  return np.zeros_like(np.asarray(dataset_dict['choice']), dtype=bool)


def _ignore_not_instructed(data_dict: Mapping[str, Any]) -> np.ndarray:
  """Returns mask of trials that are padded or ignored without instruction."""
  mask = np.zeros_like(np.asarray(data_dict['choice']), dtype=bool)
  if 'padding' in data_dict:
    mask = mask | np.asarray(data_dict['padding'], dtype=bool)
  if 'ignore' in data_dict:
    ignore = np.asarray(data_dict['ignore'], dtype=bool)
    if 'instructed' in data_dict:
      instructed = np.clip(np.asarray(data_dict['instructed']), 0, None)
      mask = mask | (ignore & ~np.asarray(instructed, dtype=bool))
    else:
      mask = mask | ignore
  return mask


def plot_2ab_sessdata(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    sess_i: int = 0,
    show_legend: bool = False,
    choice_names: Sequence[str] = ('Choose Right', 'Choose Left'),
    ax: plt.Axes | None = None,
    legend_kwargs: Mapping[str, Any] | None = None,
    ylim: tuple[float, float] | None = None,
) -> plt.Axes:
  """Plots a single session of a two-armed binary bandit task.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary containing `'choice'`
      and `'reward'`.
    sess_i: Session index to plot.
    show_legend: Whether to draw a legend for scalar traces.
    choice_names: Display labels for the top (`choice == 1`) and bottom
      (`choice == 0`) tick rows.
    ax: Optional matplotlib `Axes` to draw on. If `None`, creates a new figure.
    legend_kwargs: Optional keyword arguments forwarded to `ax.legend`.
    ylim: Optional `(ymin, ymax)` bounds for the scalar axis.

  Returns:
    The matplotlib `Axes` containing the session plot.
  """
  data_dict = _extract_dictionary(data_or_dict)
  if ax is None:
    _, ax = plt.subplots(figsize=(10, 3))

  choices = np.asarray(data_dict['choice'][sess_i])
  rewards = np.asarray(data_dict['reward'][sess_i])
  padding = (
      np.asarray(data_dict['padding'][sess_i], dtype=bool)
      if 'padding' in data_dict
      else None
  )
  if padding is not None:
    choices = choices[~padding]
    rewards = rewards[~padding]
  n_trials = int(np.sum(choices != -1))

  if not np.all(np.isin(choices, [-1, 0, 1])):
    warnings.warn(
        'Choices should be -1, 0, or 1, got: ' f'{np.unique(choices)}.'
    )
  if not np.all(np.isin(rewards, [-1, 0, 1])):
    warnings.warn(
        'Rewards should be -1, 0, or 1, got: ' f'{np.unique(rewards)}.'
    )

  choose_high = choices == 1
  choose_low = choices == 0
  rewarded = rewards == 1

  cmap = plt.get_cmap('RdYlGn')
  omission_color = cmap(0.1)
  reward_color = cmap(0.9)

  if 'scalars' in data_dict and 'scalar_names' in data_dict:
    scalars = np.asarray(data_dict['scalars'][sess_i])
    if padding is not None:
      scalars = scalars[~padding]
    scalar_names = [str(s) for s in data_dict['scalar_names']]
    if scalar_names and scalar_names[0].startswith('reward_probs'):
      scalar_colors: Sequence[Any] = [LEFT_COLOR, RIGHT_COLOR]
      ymin, ymax = 0.0, 1.0
      ylabel = 'Reward\nProbability'
    else:
      scalar_colors = sns.color_palette('colorblind')
      ymin, ymax = _scalar_range(scalars)
      ylabel = 'Agent State'
  else:
    scalar_names = []
    scalars = np.empty((0, 0))
    scalar_colors = []
    ymin, ymax = 0.0, 1.0
    ylabel = ''

  if ylim is not None:
    ymin, ymax = float(ylim[0]), float(ylim[1])

  _plot_session_scalars(
      ax,
      scalars,
      scalar_names,
      scalar_colors,
      show_legend=show_legend,
      legend_kwargs=legend_kwargs,
  )

  y_span = (ymax - ymin) if ymax > ymin else 1.0
  top = ymax + 0.25 * y_span
  bottom = ymax + 0.1 * y_span
  ax.scatter(
      np.argwhere(choose_high & rewarded),
      np.ones(int(np.sum(choose_high & rewarded))) * top,
      color=reward_color,
      marker='|',
  )
  ax.scatter(
      np.argwhere(choose_high & ~rewarded),
      np.ones(int(np.sum(choose_high & ~rewarded))) * top,
      color=omission_color,
      marker='|',
  )
  ax.scatter(
      np.argwhere(choose_low & rewarded),
      np.ones(int(np.sum(choose_low & rewarded))) * bottom,
      color=reward_color,
      marker='|',
  )
  ax.scatter(
      np.argwhere(choose_low & ~rewarded),
      np.ones(int(np.sum(choose_low & ~rewarded))) * bottom,
      color=omission_color,
      marker='|',
  )

  ax.text(
      -0.01,
      top,
      choice_names[0],
      color=RIGHT_COLOR,
      ha='right',
      va='center',
      fontsize=_SMALL_FONT,
      transform=ax.get_yaxis_transform(),
  )
  ax.text(
      -0.01,
      bottom,
      choice_names[1],
      color=LEFT_COLOR,
      ha='right',
      va='center',
      fontsize=_SMALL_FONT,
      transform=ax.get_yaxis_transform(),
  )
  _finalize_session_axes(
      ax,
      n_trials=n_trials,
      ymin=ymin,
      ymax=ymax,
      ylim=ylim,
      ylabel=ylabel,
      top_tick_y=top if ylim is not None else None,
  )
  return ax


def plot_twostep_sessdata(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    sess_i: int = 0,
    smooth_scalars: bool = True,
    show_legend: bool = False,
    ax: plt.Axes | None = None,
    legend_kwargs: Mapping[str, Any] | None = None,
    ylim: tuple[float, float] | None = None,
) -> plt.Axes:
  """Plots a single session of a two-step decision task.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary containing `'choice'`,
      `'outcome'`, `'reward'`, and `'padding'`.
    sess_i: Session index to plot.
    smooth_scalars: Whether to apply a 3-trial rolling mean to scalar traces.
    show_legend: Whether to draw a legend for scalar traces.
    ax: Optional matplotlib `Axes` to draw on. If `None`, creates a new figure.
    legend_kwargs: Optional keyword arguments forwarded to `ax.legend`.
    ylim: Optional `(ymin, ymax)` bounds for the scalar axis.

  Returns:
    The matplotlib `Axes` containing the session plot.
  """
  data_dict = _extract_dictionary(data_or_dict)
  padding = (
      np.asarray(data_dict['padding'][sess_i], dtype=bool)
      if 'padding' in data_dict
      else (np.asarray(data_dict['choice'][sess_i]) == -1)
  )
  choices = np.asarray(data_dict['choice'][sess_i])[~padding]
  outcomes = np.asarray(data_dict['outcome'][sess_i])[~padding]
  rewards = np.asarray(data_dict['reward'][sess_i])[~padding]
  n_trials = int(np.sum(choices != -1))

  cmap = plt.get_cmap('RdYlGn')
  omission_color = cmap(0.1)
  reward_color = cmap(0.9)

  if ax is None:
    _, ax = plt.subplots(figsize=(10, 3))

  if 'scalars' not in data_dict or 'scalar_names' not in data_dict:
    ylabel = ''
    ymin, ymax = 0.0, 1.0
  else:
    scalar_names = [str(s) for s in data_dict['scalar_names']]
    raw_scalars = np.asarray(data_dict['scalars'][sess_i])[~padding]
    if scalar_names and scalar_names[0].startswith('reward_prob'):
      scalars = raw_scalars[:, :2]
      scalar_names = scalar_names[:2]
      scalar_colors: Sequence[Any] = [LEFT_COLOR2, RIGHT_COLOR2]
      ymin, ymax = 0.0, 1.0
      ylabel = 'Reward\nProbability'
    elif (
        len(scalar_names) > 1
        and scalar_names[0] == 'trans_common'
        and scalar_names[1].startswith('reward_prob')
    ):
      scalars = raw_scalars[:, 1:]
      scalar_names = scalar_names[1:]
      scalar_colors = [LEFT_COLOR2, RIGHT_COLOR2]
      ymin, ymax = 0.0, 1.0
      ylabel = 'Reward\nProbability'
    else:
      scalars = raw_scalars
      scalar_colors = sns.color_palette('colorblind')
      ymin, ymax = _scalar_range(scalars)
      ylabel = 'Agent State'

    _plot_session_scalars(
        ax,
        scalars,
        scalar_names,
        scalar_colors,
        smooth_scalars=smooth_scalars,
        lw=3,
        show_legend=show_legend,
        legend_kwargs=legend_kwargs,
    )

  if ylim is not None:
    ymin, ymax = float(ylim[0]), float(ylim[1])

  y_range = (ymax - ymin) if ymax != ymin else 1.0
  top_row_y = ymax + 0.54 * y_range
  second_row_y = ymax + 0.41 * y_range
  third_row_y = ymax + 0.28 * y_range
  bottom_row_y = ymax + 0.15 * y_range

  tick_rows = [
      (0, 0, top_row_y),
      (0, 1, second_row_y),
      (1, 0, third_row_y),
      (1, 1, bottom_row_y),
  ]
  for choice_val, outcome_val, y_pos in tick_rows:
    for reward_val, color in [(1, reward_color), (0, omission_color)]:
      mask = (
          (choices == choice_val)
          & (outcomes == outcome_val)
          & (rewards == reward_val)
      )
      ax.scatter(
          np.argwhere(mask),
          np.ones(int(np.sum(mask))) * y_pos,
          color=color,
          marker='|',
          s=20,
      )

  x_outcome = -0.02
  char_width = 0.016
  row_specs = [
      (top_row_y, 'Choose Left;', ' Get Left', LEFT_COLOR, LEFT_COLOR2),
      (second_row_y, 'Choose Left;', ' Get Right', LEFT_COLOR, RIGHT_COLOR2),
      (third_row_y, 'Choose Right;', ' Get Left', RIGHT_COLOR, LEFT_COLOR2),
      (bottom_row_y, 'Choose Right;', ' Get Right', RIGHT_COLOR, RIGHT_COLOR2),
  ]
  for y_pos, choice_txt, outcome_txt, c_col, o_col in row_specs:
    outcome_width = len(outcome_txt) * char_width
    ax.text(
        x_outcome - outcome_width,
        y_pos,
        choice_txt,
        color=c_col,
        fontsize=_SMALL_FONT,
        ha='right',
        va='center',
        transform=ax.get_yaxis_transform(),
    )
    ax.text(
        x_outcome,
        y_pos,
        outcome_txt,
        color=o_col,
        fontsize=_SMALL_FONT,
        ha='right',
        va='center',
        transform=ax.get_yaxis_transform(),
    )

  _finalize_session_axes(
      ax,
      n_trials=n_trials,
      ymin=ymin,
      ymax=ymax,
      ylim=ylim,
      ylabel=ylabel,
      ylabel_x=-0.14,
  )
  return ax


def plot_novelty_bandit_sessdata(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    sess_i: int = 0,
    show_legend: bool = False,
    ax: plt.Axes | None = None,
    legend_kwargs: Mapping[str, Any] | None = None,
    ylim: tuple[float, float] | None = None,
) -> plt.Axes:
  """Plots a single session of a 3-armed novelty bandit task.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary containing `'choice'`,
      `'reward'`, `'padding'`, and `'novel_option'`.
    sess_i: Session index to plot.
    show_legend: Whether to draw a legend for scalar traces.
    ax: Optional matplotlib `Axes` to draw on. If `None`, creates a new figure.
    legend_kwargs: Optional keyword arguments forwarded to `ax.legend`.
    ylim: Optional `(ymin, ymax)` bounds for the scalar axis.

  Returns:
    The matplotlib `Axes` containing the session plot.
  """
  data_dict = _extract_dictionary(data_or_dict)
  padding = (
      np.asarray(data_dict['padding'][sess_i], dtype=bool)
      if 'padding' in data_dict
      else (np.asarray(data_dict['choice'][sess_i]) == -1)
  )
  choices = np.asarray(data_dict['choice'][sess_i])[~padding]
  rewards = np.asarray(data_dict['reward'][sess_i])[~padding]
  novel_options = np.asarray(data_dict['novel_option'][sess_i])[~padding]
  n_trials = int(np.sum(choices != -1))

  current_map = np.array([0, 1, 2], dtype=int)
  next_available_id = 3
  chosen_images: list[int] = []
  for t in range(n_trials):
    if novel_options[t] != -1 and 0 <= int(novel_options[t]) < 3:
      current_map[int(novel_options[t])] = next_available_id
      next_available_id += 1
    chosen_images.append(int(current_map[int(choices[t])]))
  chosen_images_arr = (
      np.array(chosen_images, dtype=int)
      if chosen_images
      else np.zeros(1, dtype=int)
  )

  cmap = plt.get_cmap('RdYlGn')
  omission_color = cmap(0.1)
  reward_color = cmap(0.9)

  if ax is None:
    _, ax = plt.subplots(figsize=(10, 3))

  if 'scalars' not in data_dict or 'scalar_names' not in data_dict:
    ymin, ymax = 0.0, 1.0
    ylabel = ''
  else:
    scalars = np.asarray(data_dict['scalars'][sess_i])[~padding]
    scalar_names = [str(s) for s in data_dict['scalar_names']]
    if scalar_names and scalar_names[0].startswith('reward_probs'):
      ymin, ymax = 0.0, 1.0
      ylabel = 'Reward\nProbability'
      offset = 0.02
      rng = np.random.RandomState(sess_i)
      for action_i in range(min(3, scalars.shape[-1])):
        reward_probs = scalars[:, action_i]
        change_mask = np.concatenate(
            ([True], reward_probs[1:] != reward_probs[:-1])
        )
        starts = np.where(change_mask)[0]
        ends = np.concatenate((starts[1:], [len(reward_probs)]))
        values = reward_probs[starts] + offset * action_i - offset
        for start, end, yval in zip(starts, ends, values):
          c = rng.rand(3)
          ax.plot((start, end), (yval, yval), lw=2, color=c)
    else:
      scalar_colors = sns.color_palette('colorblind')
      ymin, ymax = _scalar_range(scalars)
      ylabel = 'Agent State'
      _plot_session_scalars(
          ax,
          scalars,
          scalar_names,
          scalar_colors,
          show_legend=False,
      )
    if show_legend and scalar_names:
      ax.legend(**(dict(legend_kwargs) if legend_kwargs is not None else {}))

  if ylim is not None:
    ymin, ymax = float(ylim[0]), float(ylim[1])

  y_range = (ymax - ymin) if ymax > ymin else 1.0
  tick_bottom = ymax + 0.15 * y_range
  tick_top = ymax + 0.95 * y_range
  max_id = max(int(np.max(chosen_images_arr)), 2)
  tick_ys = tick_top - ((tick_top - tick_bottom) / max_id) * chosen_images_arr
  ax.scatter(
      np.argwhere(rewards == 1),
      tick_ys[rewards == 1],
      color=reward_color,
      marker='|',
      s=5,
  )
  ax.scatter(
      np.argwhere(rewards == 0),
      tick_ys[rewards == 0],
      color=omission_color,
      marker='|',
      s=5,
  )

  _finalize_session_axes(
      ax,
      n_trials=n_trials,
      ymin=ymin,
      ymax=ymax,
      ylim=ylim,
      ylabel=ylabel,
      prob_ticks=(0.2, 0.5, 0.8),
      prob_labels=('20%', '50%', '80%'),
      prob_ylim=(0.0, 2.0),
      top_tick_y=tick_top,
  )
  return ax


_SCALAR_GROUP_PREFIXES: Mapping[str, tuple[str, ...]] = {
    'latents': ('agent_state_',),
    'choice_probs': ('choice_prob_',),
    'payouts': ('payout_', 'reward_prob'),
}


def _filter_session_scalars(
    data_dict: Mapping[str, Any],
    scalars_to_plot: (
        Literal['all', 'latents', 'choice_probs', 'payouts']
        | Sequence[str]
        | None
    ),
) -> Mapping[str, Any]:
  """Filters `scalars` and `scalar_names` in `data_dict` for `plot_session`."""
  if scalars_to_plot is None or scalars_to_plot == 'all':
    return data_dict
  if 'scalars' not in data_dict or 'scalar_names' not in data_dict:
    return data_dict

  scalar_names = [str(s) for s in data_dict['scalar_names']]
  if isinstance(scalars_to_plot, str):
    if scalars_to_plot not in _SCALAR_GROUP_PREFIXES:
      valid = ('all', *_SCALAR_GROUP_PREFIXES)
      raise ValueError(
          f'Unknown scalars_to_plot preset {scalars_to_plot!r}; expected one'
          f' of {valid} or a sequence of scalar names.'
      )
    prefixes = _SCALAR_GROUP_PREFIXES[scalars_to_plot]
    indices = [
        i for i, name in enumerate(scalar_names) if name.startswith(prefixes)
    ]
  else:
    name_to_idx = {name: i for i, name in enumerate(scalar_names)}
    missing = [name for name in scalars_to_plot if name not in name_to_idx]
    if missing:
      raise ValueError(
          f'Requested scalar_names {missing} not found in available'
          f' scalar_names {scalar_names}.'
      )
    indices = [name_to_idx[name] for name in scalars_to_plot]

  filtered = dict(data_dict)
  filtered['scalars'] = np.asarray(data_dict['scalars'])[..., indices]
  filtered['scalar_names'] = [scalar_names[i] for i in indices]
  return filtered


def plot_session(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    sess_i: int = 0,
    *,
    task_type: types.TaskType | None = None,
    ax: plt.Axes | None = None,
    scalars_to_plot: (
        Literal['all', 'latents', 'choice_probs', 'payouts']
        | Sequence[str]
        | None
    ) = 'all',
    **kwargs: Any,
) -> plt.Axes:
  """Dispatches session plotting based on explicit `task_type`.

  Args:
    data_or_dict: A `NeuroDataset` or session feature dictionary.
    sess_i: Session index to plot.
    task_type: Task family. Defaults to `data_or_dict.task_type` when
      `data_or_dict` is a `NeuroDataset`.
    ax: Optional matplotlib `Axes` to draw on. If `None`, creates a new figure.
    scalars_to_plot: Which scalar traces to plot when `scalars`/`scalar_names`
      are present: `'all'` (default), `'latents'` (`agent_state_*`),
      `'choice_probs'` (`choice_prob_*`), `'payouts'` (`payout_*` or
      `reward_prob*`), or an explicit sequence of scalar names.
    **kwargs: Extra keyword arguments forwarded to the task-specific plotter.

  Returns:
    The matplotlib `Axes` containing the session plot.

  Raises:
    ValueError: If `task_type` is missing/invalid or `scalars_to_plot` names an
      unknown preset or scalar trace.
  """
  data_dict = _filter_session_scalars(
      _extract_dictionary(data_or_dict), scalars_to_plot
  )
  resolved_type = task_type or getattr(data_or_dict, 'task_type', None)

  if resolved_type == 'twostep':
    return plot_twostep_sessdata(data_dict, sess_i=sess_i, ax=ax, **kwargs)
  if resolved_type == 'novelty_bandit':
    return plot_novelty_bandit_sessdata(
        data_dict, sess_i=sess_i, ax=ax, **kwargs
    )
  if resolved_type == 'two_armed_bandit':
    return plot_2ab_sessdata(data_dict, sess_i=sess_i, ax=ax, **kwargs)
  raise ValueError(
      f'plot_session needs task_type in {get_args(types.TaskType)}, '
      f'got {resolved_type!r}.'
  )


def count_bouts_per_choice(
    choices: chex.Array,
    omit_from_count: chex.Array | None = None,
) -> dict[int, collections.Counter[int]]:
  """Counts contiguous bouts of identical choices per action index.

  Args:
    choices: 1D or 2D array of choice indices.
    omit_from_count: Optional boolean mask of trials to exclude (e.g. padding).

  Returns:
    Mapping from integer choice index to a `Counter` mapping bout length to
    frequency.
  """
  choices_arr = np.asarray(choices, dtype=float).copy()
  if choices_arr.size == 0:
    return {}
  if omit_from_count is not None:
    choices_arr[np.asarray(omit_from_count, dtype=bool)] = np.nan

  if choices_arr.ndim == 1:
    choices_1d = choices_arr
  else:
    sep = np.full_like(choices_arr[..., :1], np.nan)
    choices_1d = np.concatenate([choices_arr, sep], axis=-1).reshape(-1)
  choices_1d = np.concatenate([choices_1d, np.array([np.nan])])

  bout_distributions: dict[int, collections.Counter[int]] = {}
  current_bout_length = 1
  for past_choice, choice in zip(choices_1d[:-1], choices_1d[1:]):
    if np.isnan(past_choice):
      current_bout_length = 1
      continue
    if choice == past_choice:
      current_bout_length += 1
    else:
      choice_key = int(past_choice)
      bout_distributions.setdefault(
          choice_key, collections.Counter()
      )[current_bout_length] += 1
      current_bout_length = 1
  return bout_distributions


def sum_bout_dists_over_choice(
    bout_distributions: Mapping[int, collections.Counter[int]],
) -> collections.Counter[int]:
  """Sums per-choice bout-length counters across all choices."""
  summed: collections.Counter[int] = collections.Counter()
  for counter in bout_distributions.values():
    summed += counter
  return summed


def plot_bout_lengths(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    ax: plt.Axes | None = None,
    dist_type: Literal['cumulative', 'density'] = 'cumulative',
    **kwargs: Any,
) -> plt.Axes:
  """Plots the cumulative distribution (or density) of contiguous bout lengths.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary containing `'choice'`.
    ax: Optional matplotlib `Axes` to draw on. If `None`, uses `plt.gca()`.
    dist_type: Either `'cumulative'` (CDF) or `'density'` (PDF).
    **kwargs: Keyword arguments forwarded to `ax.plot`.

  Returns:
    The matplotlib `Axes` on which the distribution was plotted.
  """
  data_dict = _extract_dictionary(data_or_dict)
  choices = np.asarray(data_dict['choice'])
  omit_from_count = _ignore_not_instructed(data_dict)
  bout_per_choice = count_bouts_per_choice(
      choices=choices, omit_from_count=omit_from_count
  )
  bout_distribution = sum_bout_dists_over_choice(bout_per_choice)
  ax = ax or plt.gca()
  if not bout_distribution:
    return ax

  x_unsort, y_unsort = zip(*bout_distribution.items())
  x_sort, y_sort = zip(*sorted(zip(x_unsort, y_unsort)))
  max_len = int(np.max(x_unsort))
  x = np.arange(max_len + 1)
  y = np.zeros(max_len + 1, dtype=float)
  y[np.array(x_sort, dtype=int)] = y_sort
  x, y = x[1:], y[1:]

  if dist_type == 'cumulative':
    y = np.cumsum(y) / np.sum(y)
    ylabel = 'Cumulative Fraction\nof Bouts'
  elif dist_type == 'density':
    y = y / np.sum(y)
    ylabel = 'Fraction of Bouts'
  else:
    raise ValueError(
        f'Unknown dist_type {dist_type!r}; expected "cumulative" or "density".'
    )

  ax.plot(x, y, **kwargs)
  ax.set_xlabel('Bout Length')
  ax.set_ylabel(ylabel)
  ax.set_xscale('log')
  return ax


def _get_logistic_regressor_dataframe(
    dataset_dict: Mapping[str, Any], n_trials_back: int
) -> pd.DataFrame:
  """Builds a pandas DataFrame of lagged regressors for two-armed bandits."""
  ignore = _get_ignore(dataset_dict)
  choices = np.asarray(dataset_dict['choice'])
  rewards = np.asarray(dataset_dict['reward'])
  session_dfs = []
  for sess_i in range(rewards.shape[0]):
    df = pd.DataFrame({
        'choices': choices[sess_i],
        'rewards': rewards[sess_i],
        'ignore': ignore[sess_i],
        'session': sess_i,
    })
    for lag in range(1, n_trials_back + 1):
      df[f'choice_lag{lag}'] = 2 * df['choices'].shift(lag) - 1
      df[f'reward_lag{lag}'] = 2 * df['rewards'].shift(lag) - 1
      df[f'interaction_lag{lag}'] = (
          df[f'choice_lag{lag}'] * df[f'reward_lag{lag}']
      )
    session_dfs.append(df)

  combined_df = pd.concat(session_dfs, ignore_index=True)
  combined_df = combined_df.dropna()
  combined_df = combined_df[~combined_df['ignore']]
  return combined_df.reset_index(drop=True)


def get_logistic_lagged_regression_coefs(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    n_trials_back: int = 10,
) -> dict[str, list[float]]:
  """Computes logistic lagged regression coefficients for 2-armed bandits.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary containing `'choice'`
      and `'reward'`.
    n_trials_back: Number of past trial lags (`1..n_trials_back`) to include.

  Returns:
    Dictionary with `'choice'` and `'reward'` lag coefficient lists.
  """
  dataset_dict = _extract_dictionary(data_or_dict)
  df = _get_logistic_regressor_dataframe(
      dataset_dict, n_trials_back=n_trials_back
  )
  choice_terms = ' + '.join(
      [f'choice_lag{lag}' for lag in range(1, n_trials_back + 1)]
  )
  reward_terms = ' + '.join(
      [f'interaction_lag{lag}' for lag in range(1, n_trials_back + 1)]
  )
  formula = f'choices ~ {choice_terms} + {reward_terms}'
  params = smf.logit(formula=formula, data=df).fit(disp=False).params
  return {
      'choice': [
          float(params[f'choice_lag{lag}'])
          for lag in range(1, n_trials_back + 1)
      ],
      'reward': [
          float(params[f'interaction_lag{lag}'])
          for lag in range(1, n_trials_back + 1)
      ],
  }


def plot_logistic_trial_history_regression(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    n_trials_back: int = 5,
    ax: plt.Axes | None = None,
    label_prefix: str = '',
    linestyle: str = '-',
) -> dict[str, list[float]]:
  """Fits and plots logistic trial-history regression for a two-armed bandit.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary.
    n_trials_back: Number of past trial lags (`1..n_trials_back`).
    ax: Optional matplotlib `Axes` to draw on. If `None`, uses `plt.gca()`.
    label_prefix: Optional prefix prepended to legend labels (e.g. `'Real '`).
    linestyle: Line style for the plotted curves.

  Returns:
    Dictionary of fitted `'choice'` and `'reward'` coefficients.
  """
  coefs = get_logistic_lagged_regression_coefs(
      data_or_dict, n_trials_back=n_trials_back
  )
  ax = ax or plt.gca()
  lags = np.arange(1, n_trials_back + 1)
  ax.axhline(0.0, color='k', linewidth=0.8)
  ax.plot(
      lags,
      coefs['reward'],
      color='C0',
      linestyle=linestyle,
      marker='o',
      label=f'{label_prefix}Reward-Seeking',
  )
  ax.plot(
      lags,
      coefs['choice'],
      color='C1',
      linestyle=linestyle,
      marker='s',
      label=f'{label_prefix}Choice Perseveration',
  )
  ax.set_xlabel('Trials in the Past')
  ax.set_ylabel('Regression Coefficient')
  ax.legend()
  return coefs


def _build_conditional_logit_design(
    dataset_dict: Mapping[str, Any],
    n_trials_back: int,
    n_choices: int,
    use_novel_option: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
  """Builds vectorized `(features, chosen)` arrays for conditional logit.

  Args:
    dataset_dict: Feature dictionary with `choice`, `reward`, and optional
      `ignore`/`padding` and `novel_option` arrays of shape `(n_sessions,
      n_trials)`.
    n_trials_back: Number of past trial lags (`1..n_trials_back`) to include.
    n_choices: Number of discrete options available on each trial.
    use_novel_option: Whether to include `novel_option` lag regressors
      (`0..n_trials_back`).

  Returns:
    Tuple `(features, chosen)` where `features` has shape `(n_valid_trials,
    n_choices, n_features)` ordered as `[choice_lag1..k, reward_lag1..k,
    (novel_option_lag0..k)]`, and `chosen` has shape `(n_valid_trials,
    n_choices)` with `1.0` on the chosen arm.

  Raises:
    KeyError: If `use_novel_option` is True and `'novel_option'` is missing.
  """
  ignore = _get_ignore(dataset_dict)
  choices = np.asarray(dataset_dict['choice'])
  rewards = np.asarray(dataset_dict['reward'], dtype=np.float64)
  n_sessions, n_trials = rewards.shape
  if n_trials <= n_trials_back:
    return (
        np.empty((0, n_choices, 0), dtype=np.float64),
        np.empty((0, n_choices), dtype=np.float64),
    )

  if use_novel_option:
    if 'novel_option' not in dataset_dict:
      raise KeyError('novel_option is required when use_novel_option=True.')
    novel_option = np.asarray(dataset_dict['novel_option'])
  else:
    novel_option = None

  valid_rewards = rewards[~ignore]
  grand_mean_reward = (
      float(np.mean(valid_rewards)) if valid_rewards.size > 0 else 0.0
  )
  relative_reward = rewards - grand_mean_reward

  # Per-alternative indicators of shape (n_sessions, n_trials, n_choices).
  arms = np.arange(n_choices)[None, None, :]
  choice_ind = (choices[:, :, None] == arms).astype(np.float64)
  chosen_sign = 2.0 * choice_ind - 1.0
  reward_feat = chosen_sign * relative_reward[:, :, None]

  # Slice lagged features for target trials t in [n_trials_back, n_trials).
  # Each block has shape (n_sessions, n_target, n_choices).
  n_target = n_trials - n_trials_back
  feature_blocks: list[np.ndarray] = [
      choice_ind[:, n_trials_back - lag : n_trials - lag, :]
      for lag in range(1, n_trials_back + 1)
  ]
  feature_blocks.extend(
      reward_feat[:, n_trials_back - lag : n_trials - lag, :]
      for lag in range(1, n_trials_back + 1)
  )
  if novel_option is not None:
    novel_ind = (novel_option[:, :, None] == arms).astype(np.float64)
    feature_blocks.extend(
        novel_ind[:, n_trials_back - lag : n_trials - lag, :]
        for lag in range(0, n_trials_back + 1)
    )

  # Stack into (n_sessions * n_target, n_choices, n_features).
  features = np.stack(feature_blocks, axis=-1).reshape(
      n_sessions * n_target, n_choices, -1
  )
  chosen = choice_ind[:, n_trials_back:, :].reshape(
      n_sessions * n_target, n_choices
  )
  target_ignore = ignore[:, n_trials_back:].reshape(n_sessions * n_target)

  finite_mask = np.all(np.isfinite(features), axis=(1, 2))
  has_valid_choice = np.sum(chosen, axis=1) == 1
  keep = ~target_ignore & finite_mask & has_valid_choice
  return features[keep], chosen[keep]


def _fit_conditional_logit(
    features: np.ndarray, chosen: np.ndarray
) -> np.ndarray:
  """Fits McFadden conditional logit MLE via BFGS with analytic gradients.

  Args:
    features: Per-alternative design tensor of shape `(n_trials, n_choices,
      n_features)`.
    chosen: Binary chosen-arm indicator of shape `(n_trials, n_choices)`.

  Returns:
    Fitted coefficient vector of shape `(n_features,)`.

  Raises:
    ValueError: If `features` contains zero valid trials.
  """
  n_trials, _, n_features = features.shape
  if n_trials == 0:
    raise ValueError('No valid trials available for conditional logit fit.')

  def _mean_nll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
    # Utility u[t, c] = features[t, c] @ beta, shape (n_trials, n_choices).
    utilities = np.einsum('tck,k->tc', features, beta)
    log_probs = utilities - special.logsumexp(utilities, axis=1, keepdims=True)
    mean_nll = -float(np.sum(chosen * log_probs)) / n_trials
    probs = np.exp(log_probs)
    grad = np.einsum('tc,tck->k', probs - chosen, features) / n_trials
    return mean_nll, grad

  result = optimize.minimize(
      _mean_nll_and_grad,
      x0=np.zeros(n_features, dtype=np.float64),
      method='BFGS',
      jac=True,
      options={'gtol': 1e-8},
  )
  return result.x


def get_conditional_logit_lagged_regression_coefs(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    n_trials_back: int = 5,
    n_choices: int = 3,
    use_novel_option: bool = True,
) -> dict[str, list[float]]:
  """Computes conditional-logit lagged regression coefficients.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary.
    n_trials_back: Number of past trial lags (`1..n_trials_back`) to include.
    n_choices: Number of discrete options available on each trial.
    use_novel_option: Whether to include `novel_option` lag regressors (`0..k`).

  Returns:
    Dictionary mapping `'choice'`, `'reward'`, and (if `use_novel_option`)
    `'novel_option'` to lists of fitted lag coefficients.
  """
  dataset_dict = _extract_dictionary(data_or_dict)
  features, chosen = _build_conditional_logit_design(
      dataset_dict,
      n_trials_back=n_trials_back,
      n_choices=n_choices,
      use_novel_option=use_novel_option,
  )
  beta = _fit_conditional_logit(features, chosen)

  out = {
      'choice': [float(x) for x in beta[:n_trials_back]],
      'reward': [float(x) for x in beta[n_trials_back : 2 * n_trials_back]],
  }
  if use_novel_option:
    out['novel_option'] = [float(x) for x in beta[2 * n_trials_back :]]
  return out


def plot_conditional_logit_trial_history_regression(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    n_trials_back: int = 5,
    n_choices: int = 3,
    use_novel_option: bool = True,
    ax: plt.Axes | None = None,
    label_prefix: str = '',
    linestyle: str = '-',
) -> dict[str, list[float]]:
  """Fits and plots conditional-logit trial-history regression.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary.
    n_trials_back: Number of past trial lags (`1..n_trials_back`).
    n_choices: Number of discrete options per trial.
    use_novel_option: Whether to include `novel_option` regressors.
    ax: Optional matplotlib `Axes` to draw on. If `None`, uses `plt.gca()`.
    label_prefix: Optional prefix prepended to legend labels.
    linestyle: Line style for plotted curves.

  Returns:
    Dictionary of fitted lag coefficients.
  """
  coefs = get_conditional_logit_lagged_regression_coefs(
      data_or_dict,
      n_trials_back=n_trials_back,
      n_choices=n_choices,
      use_novel_option=use_novel_option,
  )
  ax = ax or plt.gca()
  lags = np.arange(1, n_trials_back + 1)
  ax.axhline(0.0, color='k', linewidth=0.8)
  ax.plot(
      lags,
      coefs['reward'],
      color='C0',
      linestyle=linestyle,
      marker='o',
      label=f'{label_prefix}Reward',
  )
  ax.plot(
      lags,
      coefs['choice'],
      color='C1',
      linestyle=linestyle,
      marker='s',
      label=f'{label_prefix}Choice',
  )
  if use_novel_option and 'novel_option' in coefs:
    novel_lags = np.arange(0, n_trials_back + 1)
    ax.plot(
        novel_lags,
        coefs['novel_option'],
        color='C2',
        linestyle=linestyle,
        marker='^',
        label=f'{label_prefix}Novel Option',
    )
  ax.set_xlabel('Trials in the Past')
  ax.set_ylabel('Regression Coefficient')
  ax.legend()
  return coefs


def _extract_twostep_common_indicator(
    dataset_dict: Mapping[str, Any],
) -> np.ndarray:
  """Extracts two-step common-transition indicator `(n_sessions, n_trials)`."""
  if 'scalars' in dataset_dict and 'scalar_names' in dataset_dict:
    scalar_names = [str(s) for s in dataset_dict['scalar_names']]
    if 'trans_common' in scalar_names:
      idx = scalar_names.index('trans_common')
      return np.asarray(dataset_dict['scalars'][..., idx], dtype=float)
  if 'congruent' in dataset_dict:
    return np.asarray(dataset_dict['congruent'], dtype=float)
  if 'outcome' in dataset_dict:
    return (
        np.asarray(dataset_dict['choice'])
        == np.asarray(dataset_dict['outcome'])
    ).astype(float)
  raise KeyError(
      'Two-step regression requires trans_common in scalars, congruent, or '
      'outcome in dataset_dict.'
  )


def _get_twostep_regressor_dataframe(
    dataset_dict: Mapping[str, Any], n_trials_back: int
) -> pd.DataFrame:
  """Builds a DataFrame with `cr`, `co`, `ur`, `uo` lagged regressors."""
  ignore = _get_ignore(dataset_dict)
  choices = np.asarray(dataset_dict['choice'])
  rewards = np.asarray(dataset_dict['reward'])
  common = _extract_twostep_common_indicator(dataset_dict)
  all_dfs = []
  for sess_i in range(rewards.shape[0]):
    df = pd.DataFrame({
        'choices': choices[sess_i],
        'rewards': rewards[sess_i],
        'ignore': ignore[sess_i],
        'common': common[sess_i],
        'session': sess_i,
    })
    for lag in range(1, n_trials_back + 1):
      lagged_choice_sign = 2 * df['choices'].shift(lag) - 1
      lagged_rewards = df['rewards'].shift(lag)
      lagged_common = df['common'].shift(lag)
      df[f'cr_lag{lag}'] = (
          lagged_choice_sign * lagged_rewards * lagged_common
      )
      df[f'co_lag{lag}'] = (
          lagged_choice_sign * (1 - lagged_rewards) * lagged_common
      )
      df[f'ur_lag{lag}'] = (
          lagged_choice_sign * lagged_rewards * (1 - lagged_common)
      )
      df[f'uo_lag{lag}'] = (
          lagged_choice_sign * (1 - lagged_rewards) * (1 - lagged_common)
      )
    all_dfs.append(df)

  combined_df = pd.concat(all_dfs, ignore_index=True)
  combined_df = combined_df.dropna()
  combined_df = combined_df[~combined_df['ignore']]
  return combined_df.reset_index(drop=True)


def get_twostep_lagged_regression_coefs(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    n_trials_back: int = 5,
) -> dict[str, list[float]]:
  """Computes two-step transition-by-outcome lagged regression coefficients.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary from a two-step task.
    n_trials_back: Number of past trial lags (`1..n_trials_back`) to include.

  Returns:
    Dictionary mapping `'cr'` (Common-Rewarded), `'co'` (Common-Omission),
    `'ur'` (Rare-Rewarded), and `'uo'` (Rare-Omission) to lists of lag
    coefficients.
  """
  dataset_dict = _extract_dictionary(data_or_dict)
  df = _get_twostep_regressor_dataframe(dataset_dict, n_trials_back)
  rhs_terms = []
  for cond in ('cr', 'co', 'ur', 'uo'):
    for lag in range(1, n_trials_back + 1):
      rhs_terms.append(f'{cond}_lag{lag}')
  formula = 'choices ~ ' + ' + '.join(rhs_terms)
  params = smf.logit(formula=formula, data=df).fit(disp=False).params
  return {
      cond: [
          float(params[f'{cond}_lag{lag}'])
          for lag in range(1, n_trials_back + 1)
      ]
      for cond in ('cr', 'co', 'ur', 'uo')
  }


def plot_twostep_trial_history_regression(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    n_trials_back: int = 5,
    ax: plt.Axes | None = None,
    label_prefix: str = '',
    linestyle: str = '-',
) -> dict[str, list[float]]:
  """Fits and plots two-step transition-by-outcome trial-history regression.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary from a two-step task.
    n_trials_back: Number of past trial lags (`1..n_trials_back`).
    ax: Optional matplotlib `Axes` to draw on. If `None`, uses `plt.gca()`.
    label_prefix: Optional prefix prepended to legend labels.
    linestyle: Line style for plotted curves.

  Returns:
    Dictionary of fitted `'cr'`, `'co'`, `'ur'`, and `'uo'` lag coefficients.
  """
  coefs = get_twostep_lagged_regression_coefs(
      data_or_dict, n_trials_back=n_trials_back
  )
  ax = ax or plt.gca()
  lags = np.arange(1, n_trials_back + 1)
  ax.axhline(0.0, color='k', linewidth=0.8)
  labels = {
      'cr': 'Common + Rewarded',
      'co': 'Common + Omission',
      'ur': 'Rare + Rewarded',
      'uo': 'Rare + Omission',
  }
  for i, (cond, label) in enumerate(labels.items()):
    ax.plot(
        lags,
        coefs[cond],
        color=f'C{i}',
        linestyle=linestyle,
        marker='o',
        label=f'{label_prefix}{label}',
    )
  ax.set_xlabel('Trials in the Past')
  ax.set_ylabel('Regression Coefficient')
  ax.legend()
  return coefs


def plot_trial_history_regression(
    data_or_dict: neuro_dataset.NeuroDataset | Mapping[str, Any],
    n_trials_back: int = 5,
    *,
    task_type: types.TaskType | None = None,
    ax: plt.Axes | None = None,
    label_prefix: str = '',
    linestyle: str = '-',
) -> dict[str, list[float]]:
  """Dispatches trial-history regression plotting based on explicit `task_type`.

  Args:
    data_or_dict: A `NeuroDataset` or feature dictionary.
    n_trials_back: Number of past trial lags (`1..n_trials_back`).
    task_type: Task family. Defaults to `data_or_dict.task_type` when
      `data_or_dict` is a `NeuroDataset`.
    ax: Optional matplotlib `Axes` to draw on. If `None`, uses `plt.gca()`.
    label_prefix: Optional prefix prepended to legend labels.
    linestyle: Line style for plotted curves.

  Returns:
    Dictionary of fitted lag coefficients for the task's regression model.

  Raises:
    ValueError: If `task_type` is missing or not a `types.TaskType`.
  """
  data_dict = _extract_dictionary(data_or_dict)
  resolved_type = task_type or getattr(data_or_dict, 'task_type', None)

  if resolved_type == 'twostep':
    return plot_twostep_trial_history_regression(
        data_dict,
        n_trials_back=n_trials_back,
        ax=ax,
        label_prefix=label_prefix,
        linestyle=linestyle,
    )
  if resolved_type == 'novelty_bandit':
    return plot_conditional_logit_trial_history_regression(
        data_dict,
        n_trials_back=n_trials_back,
        n_choices=3,
        use_novel_option=True,
        ax=ax,
        label_prefix=label_prefix,
        linestyle=linestyle,
    )
  if resolved_type == 'two_armed_bandit':
    return plot_logistic_trial_history_regression(
        data_dict,
        n_trials_back=n_trials_back,
        ax=ax,
        label_prefix=label_prefix,
        linestyle=linestyle,
    )
  raise ValueError(
      'plot_trial_history_regression needs task_type in '
      f'{get_args(types.TaskType)}, got {resolved_type!r}.'
  )


def single_to_multisubject(
    all_single_subject_data: Sequence[Any],
) -> dict[str, chex.Array]:
  """Concatenates a sequence of single-subject datasets into one padded dict."""
  data_concat: dict[str, list[np.ndarray]] = {}
  max_session_length = 0
  for data in all_single_subject_data:
    data_dict = _extract_dictionary(data)
    if 'choice' not in data_dict:
      raise KeyError('Choice not in dictionary!')
    choice_shape = np.shape(data_dict['choice'])
    if len(choice_shape) != 2:
      raise ValueError(f'Incorrect dimensions for choice: {len(choice_shape)}')
    max_session_length = max(max_session_length, choice_shape[1])

  for data in all_single_subject_data:
    data_dict = _extract_dictionary(data)
    for k, v in data_dict.items():
      if k not in types.PADDING_VALUES:
        continue
      v_arr = np.asarray(v)
      if v_arr.ndim == 1:
        data_concat.setdefault(k, []).append(v_arr)
        continue
      pad_value = types.PADDING_VALUES[k]
      padded_shape = (v_arr.shape[0], max_session_length) + v_arr.shape[2:]
      padded_v = pad_value * np.ones(padded_shape, dtype=v_arr.dtype)
      padded_v[:, : v_arr.shape[1], ...] = v_arr
      data_concat.setdefault(k, []).append(padded_v)

  return {k: np.concatenate(v) for k, v in data_concat.items()}


def single_to_multisubject_many_seeds(
    all_single_subject_data: Mapping[str, Sequence[Any]],
) -> dict[str, dict[str, chex.Array]]:
  """Applies `single_to_multisubject` across a mapping of seeds."""
  return {
      seed: single_to_multisubject(data_per_seed)
      for seed, data_per_seed in all_single_subject_data.items()
  }

