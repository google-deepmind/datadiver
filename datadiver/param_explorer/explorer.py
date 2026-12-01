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

"""Interactive parameter-explorer widget for behavioral models."""

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

from datadiver.library import neuro_dataset
from datadiver.library import types
from datadiver.param_explorer import plotting
from datadiver.param_explorer import probes
from datadiver.param_explorer import transforms
from datadiver.param_explorer import unroll
from IPython import display
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np

# Number of discrete steps across a slider's range, and decimal places to round
# the resulting step size to.
_NUM_SLIDER_STEPS = 200.0
_SLIDER_STEP_DECIMALS = 6


def round_down_one_sig_fig(x: float) -> float:
  """Rounds `x` downward (towards -inf) to 1 significant digit."""
  if x == 0.0 or abs(x) < 1e-12:
    return 0.0
  if x < 0.0:
    return -round_up_one_sig_fig(-x)
  exp = int(math.floor(math.log10(x)))
  scale = 10.0**exp
  scaled = round(x / scale, 9)
  d = int(math.floor(scaled))
  if d < 1:
    d = 1
  res = d * scale
  return round(float(res), max(0, -exp))


def round_up_one_sig_fig(x: float) -> float:
  """Rounds `x` upward (towards +inf) to 1 significant digit."""
  if x == 0.0 or abs(x) < 1e-12:
    return 0.0
  if x < 0.0:
    return -round_down_one_sig_fig(-x)
  exp = int(math.floor(math.log10(x)))
  scale = 10.0**exp
  scaled = round(x / scale, 9)
  d = int(math.ceil(scaled))
  res = d * scale
  return round(float(res), max(0, -exp))


def precompute_explorer_axis_limits(
    model_fun: Callable[..., Any] | None,
    spec: Any,
    params_avg: Any,
    prog_info: Mapping[str, Any] | None,
    sessions: Mapping[str, Mapping[str, Any]],
    program_name: str = 'model',
) -> tuple[tuple[float, float], list[tuple[float, float]]]:
  """Precomputes empirical axis limits by rolling out on probe/real sessions."""
  if model_fun is None:
    return (0.0, 1.0), [(0.0, 1.0)]

  # Median, min and max fitted parameters bracket the range the sliders can
  # reach, so rolling those out bounds the states the user can produce.
  reparam = transforms.get_reparameterized_params(params_avg, prog_info)
  test_param_vectors = [
      transforms.get_raw_params(np.median(reparam, axis=0), prog_info),
      transforms.get_raw_params(np.min(reparam, axis=0), prog_info),
      transforms.get_raw_params(np.max(reparam, axis=0), prog_info),
  ]

  # Two probe regimes and the real session are enough to find the extremes;
  # rolling out all six probes triples the setup cost for nothing.
  rollout_sessions = []
  probes_added = 0
  real_added = 0
  for sess_data in sessions.values():
    is_real = sess_data.get('is_real', False)
    if (is_real and real_added < 1) or (not is_real and probes_added < 2):
      rollout_sessions.append(sess_data)
      if is_real:
        real_added += 1
      else:
        probes_added += 1

  per_state_mins = None
  per_state_maxs = None
  arg_specs = (
      getattr(spec, 'agent_signature', None) or types.DEFAULT_AGENT_SIGNATURE
  )

  for p_vec in test_param_vectors:
    for sess_data in rollout_sessions:
      try:
        states, _ = unroll.compute_model_states(
            model_fun,
            arg_specs,
            p_vec,
            sess_data,
            paddings=sess_data.get('padding', None),
        )
        if states.size > 0:
          n_cols = states.shape[1]
          if (
              per_state_mins is None
              or per_state_maxs is None
              or len(per_state_mins) != n_cols
          ):
            per_state_mins = np.full(n_cols, np.inf)
            per_state_maxs = np.full(n_cols, -np.inf)
          for col in range(n_cols):
            col_vals = states[:, col]
            valid_vals = col_vals[~np.isnan(col_vals)]
            if valid_vals.size > 0:
              per_state_mins[col] = min(
                  per_state_mins[col], float(np.min(valid_vals))
              )
              per_state_maxs[col] = max(
                  per_state_maxs[col], float(np.max(valid_vals))
              )
      except Exception as e:  # pylint: disable=broad-except
        # One failed rollout only widens the limits, so carry on, but say so:
        # silently falling back to (0, 1) makes a broken model look like a
        # model whose states happen to sit in the unit interval.
        print(
            f'  Axis-limit rollout failed for {program_name} '
            f'({type(e).__name__}: {e}).'
        )

  if (
      per_state_mins is None
      or per_state_maxs is None
      or len(per_state_mins) == 0
  ):
    return (0.0, 1.0), [(0.0, 1.0)]

  per_state_limits = []
  for col in range(len(per_state_mins)):
    min_col = per_state_mins[col]
    max_col = per_state_maxs[col]
    if np.isinf(min_col) or np.isinf(max_col):
      ymin_col, ymax_col = 0.0, 1.0
    else:
      raw_min = 0.0 if min_col >= -0.05 else float(min_col)
      raw_max = float(max_col)
      if raw_max <= raw_min:
        raw_max = raw_min + 1.0
      ymin_col = round_down_one_sig_fig(raw_min)
      ymax_col = round_up_one_sig_fig(raw_max)
      if ymin_col == ymax_col:
        scale = (
            10.0 ** int(math.floor(math.log10(abs(ymin_col))))
            if ymin_col != 0.0
            else 0.1
        )
        ymin_col = round_down_one_sig_fig(ymin_col - scale)
        ymax_col = round_up_one_sig_fig(ymax_col + scale)
    per_state_limits.append((ymin_col, ymax_col))

  overall_ymin = min(lim[0] for lim in per_state_limits)
  overall_ymax = max(lim[1] for lim in per_state_limits)
  return (overall_ymin, overall_ymax), per_state_limits


# --- Interactive Widget Tool ---


def label_probe_sessions(
    program_name: str,
    probe_dict: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
  """Wraps raw probe regimes in the session records the explorer consumes."""
  sessions = {}
  for probe_name, probe_data in probe_dict.items():
    if probe_name.startswith(('Probe:', 'Real:')):
      key = probe_name
    else:
      key = f'Probe: {probe_name}'
    sessions[key] = {
        **probe_data,
        'padding': probe_data.get('padding', None),
        'title': f'{program_name} | {key}',
        'subject_ind': None,
        'sess_ind': None,
        'is_real': False,
        'label': key,
    }
  return sessions


def _build_param_sliders(
    reparam_params: np.ndarray,
    param_names: list[str],
    continuous_update: bool,
) -> list[widgets.FloatSlider]:
  """Builds one slider per parameter, ranged over the fitted values.

  Args:
    reparam_params: Interpretable fitted parameters, shape
      (n_subjects, n_params), giving each slider its range and default.
    param_names: One label per column of reparam_params.
    continuous_update: Whether sliders fire while being dragged.

  Returns:
    A list of sliders, positionally aligned with param_names. A list rather
    than a dict keyed by name: two parameters sharing a name would otherwise
    collapse into one slider, and both indices would read the same value with
    no visible sign that a slider is missing.
  """
  sliders = []
  for i, name in enumerate(param_names):
    p_vals = reparam_params[:, i]
    p_min = float(np.min(p_vals))
    p_max = float(np.max(p_vals))
    p_med = float(np.median(p_vals))
    slider_min = round_down_one_sig_fig(p_min)
    slider_max = round_up_one_sig_fig(p_max)
    if slider_min == slider_max:
      scale = (
          10.0 ** int(math.floor(math.log10(abs(slider_min))))
          if slider_min != 0.0
          else 0.1
      )
      slider_min = round_down_one_sig_fig(slider_min - scale)
      slider_max = round_up_one_sig_fig(slider_max + scale)
    span = max(float(slider_max - slider_min), 1e-6)
    step = round(span / _NUM_SLIDER_STEPS, _SLIDER_STEP_DECIMALS) or 1e-4
    sliders.append(
        widgets.FloatSlider(
            value=round(p_med, 4),
            min=slider_min,
            max=slider_max,
            step=step,
            description=name,
            continuous_update=continuous_update,
            readout_format='.3g',
            layout=widgets.Layout(width='450px'),
            style={'description_width': '160px'},
        )
    )
  return sliders


def sample_real_session_from_dataset(
    program_name: str,
    dataset: neuro_dataset.NeuroDataset,
    n_subjects: int,
    rng: np.random.Generator,
    *,
    subject_ind: int | None = None,
    agent_signature: Sequence[types.ArgSpec] | None = None,
) -> dict[str, Any] | None:
  """Draws a random real session from a `NeuroDataset`.

  Args:
    program_name: Name of the active model program (for plot title formatting).
    dataset: `NeuroDataset` containing behavioral sessions.
    n_subjects: Number of fitted subject rows available.
    rng: NumPy random generator.
    subject_ind: Optional pre-selected subject index when `dataset` is already
      sliced to a single subject.
    agent_signature: Optional override for per-trial input `ArgSpec`s.

  Returns:
    A dictionary with keys `'key'`, `'subject_ind'`, `'subject_label'`, and
    `'data'`, or `None` if no subjects or sessions are available in `dataset`.
  """
  if n_subjects <= 0 and dataset.n_subjects <= 0:
    return None

  dictionary = dataset.dictionary
  n_total_sess = np.asarray(dictionary['choice']).shape[0]
  if subject_ind is not None:
    session_indices = np.arange(n_total_sess)
    subject_label: int | None = subject_ind
  elif dataset.has_subject_index and 'subject_id' in dictionary:
    subject_ids = dataset.subject_ids
    if not subject_ids:
      return None
    max_subj = min(n_subjects, len(subject_ids)) or len(subject_ids)
    subj_pos = int(rng.integers(0, max_subj))
    subject_id = subject_ids[subj_pos]
    subj_mask = np.asarray(dictionary['subject_id']).reshape(-1) == int(
        subject_id
    )
    session_indices = np.flatnonzero(subj_mask)
    subject_ind = subj_pos
    subject_label = subject_id
  else:
    session_indices = np.arange(n_total_sess)
    subject_ind = None
    subject_label = None

  n_sess = len(session_indices)
  if n_sess <= 0:
    return None
  local_sess_i = int(rng.integers(0, n_sess))
  global_sess_i = int(session_indices[local_sess_i])
  if subject_label is None:
    name = f'Real: Sess {local_sess_i}'
    title = f'{program_name} | Real: Session {local_sess_i}'
  else:
    name = f'Real: Subject {subject_label}, Sess {local_sess_i}'
    title = (
        f'{program_name} | Real: Subject {subject_label}, '
        f'Session {local_sess_i}'
    )

  if agent_signature is not None:
    sig = agent_signature
  else:
    sig = (
        getattr(dataset, 'agent_signature', None)
        or types.DEFAULT_AGENT_SIGNATURE
    )
  paddings = (
      np.asarray(dictionary['padding'][global_sess_i])
      if 'padding' in dictionary
      else None
  )
  sess_data: dict[str, Any] = {
      arg_spec.name: np.asarray(dictionary[arg_spec.name][global_sess_i])
      for arg_spec in sig
  }
  sess_data.update({
      'padding': paddings,
      'title': title,
      'subject_ind': subject_ind,
      'subject_label': subject_label,
      'sess_ind': local_sess_i,
      'is_real': True,
      'label': name,
  })
  return {
      'key': name,
      'subject_ind': subject_ind,
      'subject_label': subject_label,
      'data': sess_data,
  }


def create_interactive_probe_tool(
    program_name: str,
    params_avg: Any,
    *,
    model_fun: Callable[..., Any] | None = None,
    spec: Any = None,
    prog_info: Mapping[str, Any] | None = None,
    probe_dict: Mapping[str, Mapping[str, Any]] | None = None,
    dataset: neuro_dataset.NeuroDataset | None = None,
    sample_real_session_fn: (
        Callable[[str, int, np.random.Generator], dict[str, Any] | None] | None
    ) = None,
    has_subject_index: bool | None = None,
    continuous_update: bool = True,
    include_real_session: bool = True,
    seed: int | None = None,
) -> widgets.Widget | None:
  """Creates an interactive widget for exploring model dynamics.

  Args:
    program_name: Model function name.
    params_avg: Raw fitted parameters, shape `(n_subjects, n_params)`.
    model_fun: Compiled model function to unroll.
    spec: `NeuroDataset` or dataset spec; defaults to `dataset`.
    prog_info: Optional metadata dict with `'param_names'`, `'param_transforms'`
      and `'state_names'`.
    probe_dict: Optional probe regimes; defaults to task-specific probe regimes.
    dataset: Optional `NeuroDataset` for sampling real sessions.
    sample_real_session_fn: Optional custom callback `(program_name, n_subjects,
      rng) -> sampled_dict` for drawing real sessions.
    has_subject_index: Optional override indicating whether real sessions map to
      fitted subjects.
    continuous_update: Whether sliders redraw while being dragged.
    include_real_session: Whether to seed the session list with one randomly
      drawn real session alongside the probe regimes.
    seed: Optional seed for the session draw.

  Returns:
    The assembled `ipywidgets.VBox` widget, or None if `ipywidgets` is absent.
  """
  if widgets is None:
    print('ipywidgets not available in this environment.')
    return None

  # Shown while the slow setup runs, then hidden once the controls and the
  # first figure are on screen. This is a widget rather than a print because a
  # print cannot be retracted: clear_output would wipe the whole pane.
  status = widgets.HTML(
      '<i>Preparing the explorer: compiling the model and computing axis '
      'limits. This takes a few seconds.</i>'
  )
  display.display(status)
  try:
    return _build_probe_tool(
        program_name=program_name,
        params_avg=params_avg,
        model_fun=model_fun,
        spec=spec,
        prog_info=prog_info,
        probe_dict=probe_dict,
        dataset=dataset,
        sample_real_session_fn=sample_real_session_fn,
        has_subject_index=has_subject_index,
        continuous_update=continuous_update,
        include_real_session=include_real_session,
        seed=seed,
    )
  finally:
    # In a finally block so that a failure during setup does not leave the
    # message on screen forever, directly above its own traceback. Hidden
    # rather than emptied so it leaves no blank line behind.
    status.layout.display = 'none'


def _build_probe_tool(
    program_name: str,
    params_avg: Any,
    model_fun: Callable[..., Any] | None,
    spec: Any,
    prog_info: Mapping[str, Any] | None,
    probe_dict: Mapping[str, Mapping[str, Any]] | None,
    dataset: neuro_dataset.NeuroDataset | None,
    sample_real_session_fn: (
        Callable[[str, int, np.random.Generator], dict[str, Any] | None] | None
    ),
    has_subject_index: bool | None,
    continuous_update: bool,
    include_real_session: bool,
    seed: int | None,
) -> widgets.VBox:
  """Builds the explorer widget. See `create_interactive_probe_tool`."""
  if spec is None:
    spec = dataset

  params_arr = np.asarray(params_avg, dtype=float)
  if params_arr.ndim == 1:
    params_arr = params_arr[None, :]

  if probe_dict is None:
    probe_builder = getattr(spec, 'probe_builder', None)
    if callable(probe_builder):
      probe_dict = probe_builder()
    else:
      task_type = getattr(spec, 'task_type', None) or 'two_armed_bandit'
      probe_dict = probes.create_probe_sessions_for_task(task_type)
  sessions = label_probe_sessions(program_name, probe_dict)

  rng = np.random.default_rng(seed)
  n_subjects = params_arr.shape[0]
  current_real_key = None
  current_subject_ind = None
  current_subject_label = None

  def _draw_real() -> dict[str, Any] | None:
    if sample_real_session_fn is not None:
      return sample_real_session_fn(program_name, n_subjects, rng)
    if dataset is not None:
      return sample_real_session_from_dataset(
          program_name, dataset, n_subjects, rng
      )
    return None

  if include_real_session:
    try:
      sampled = _draw_real()
      if sampled:
        current_real_key = sampled['key']
        current_subject_ind = sampled['subject_ind']
        current_subject_label = sampled.get(
            'subject_label', current_subject_ind
        )
        sessions[current_real_key] = sampled['data']
    except Exception as e:  # pylint: disable=broad-except
      # Real sessions are optional: the probe regimes alone are enough to drive
      # the explorer, so report the failure and carry on.
      print(
          f'Could not load a real session ({type(e).__name__}: {e}). '
          'Continuing with probe sessions only.',
          flush=True,
      )

  state_ylim, per_state_limits = precompute_explorer_axis_limits(
      model_fun=model_fun,
      spec=spec,
      params_avg=params_arr,
      prog_info=prog_info,
      sessions=sessions,
      program_name=program_name,
  )

  reparam_params_avg = transforms.get_reparameterized_params(
      params_arr, prog_info
  )
  n_params = params_arr.shape[1]
  param_names = (
      list(prog_info.get('param_names', [f'phi_{i}' for i in range(n_params)]))
      if prog_info
      else [f'phi_{i}' for i in range(n_params)]
  )
  n_active = min(n_params, len(param_names))
  sliders = _build_param_sliders(
      reparam_params_avg[:, :n_active],
      param_names[:n_active],
      continuous_update,
  )

  n_states = len(per_state_limits) if model_fun is not None else 0
  if prog_info and 'state_names' in prog_info:
    n_states = max(n_states, len(prog_info['state_names']))

  if prog_info and 'state_names' in prog_info:
    state_names = list(prog_info['state_names'][:n_states])
    if len(state_names) < n_states:
      state_names += [f'state_{i}' for i in range(len(state_names), n_states)]
  else:
    state_names = [f'state_{i}' for i in range(n_states)]

  state_checkboxes = [
      widgets.Checkbox(
          value=True,
          description=name,
          indent=False,
          layout=widgets.Layout(width='auto', margin='0 14px 0 0'),
      )
      for name in state_names
  ]

  session_dropdown = widgets.Dropdown(
      options=list(sessions.keys()),
      value=list(sessions.keys())[0],
      description='Session / Regime:',
      layout=widgets.Layout(width='420px'),
      style={'description_width': '130px'},
  )

  if has_subject_index is None:
    if dataset is not None:
      has_subject_index = dataset.has_subject_index
    else:
      has_subject_index = bool(getattr(spec, 'has_subject_index', True))

  new_real_btn = widgets.Button(
      description='🎲 New Real Session',
      button_style='primary',
      tooltip=(
          'Draw a new random subject and session from the real dataset'
          if has_subject_index
          else 'Draw a new random session from the real dataset'
      ),
      layout=widgets.Layout(width='170px'),
  )

  fit_subj_desc = (
      f'Set to Subject {current_subject_label} Params'
      if current_subject_ind is not None
      else 'Set to Subject Params'
  )
  if has_subject_index:
    fit_subj_tooltip = "Set parameter sliders to this subject's fitted values"
  else:
    fit_subj_tooltip = (
        'Unavailable for this dataset: sessions cannot be matched to a '
        'fitted subject'
    )
  fit_subj_btn = widgets.Button(
      description=fit_subj_desc,
      button_style='warning',
      tooltip=fit_subj_tooltip,
      layout=widgets.Layout(width='180px'),
      disabled=current_subject_ind is None,
  )

  reset_btn = widgets.Button(
      description='Set to Median Params',
      button_style='info',
      tooltip='Set all parameter sliders to population median values',
      layout=widgets.Layout(width='170px'),
  )

  def _session_n_valid(sess):
    paddings = sess.get('padding')
    if paddings is None:
      return len(sess['choice'])
    return int(np.sum(~np.asarray(paddings, dtype=bool)))

  y_span = max(float(state_ylim[1] - state_ylim[0]), 1e-3)
  ylim_slider = widgets.FloatRangeSlider(
      value=[float(state_ylim[0]), float(state_ylim[1])],
      min=float(state_ylim[0]),
      max=float(state_ylim[1]),
      step=round(y_span / _NUM_SLIDER_STEPS, _SLIDER_STEP_DECIMALS) or 1e-3,
      description='Agent State Range',
      orientation='vertical',
      continuous_update=continuous_update,
      readout=False,
      layout=widgets.Layout(height='260px', width='130px'),
  )
  ylim_readout = widgets.Label(
      value=f'{state_ylim[0]:.3g} – {state_ylim[1]:.3g}',
  )

  init_n_valid = max(_session_n_valid(sessions[session_dropdown.value]), 1)
  xlim_slider = widgets.IntRangeSlider(
      value=[0, init_n_valid],
      min=0,
      max=init_n_valid,
      step=1,
      description='Trial range:',
      continuous_update=continuous_update,
      layout=widgets.Layout(width='720px'),
      style={'description_width': '90px'},
  )

  out = widgets.Output()

  def _reset_xlim_for_session(sess):
    n_valid = max(_session_n_valid(sess), 1)
    xlim_slider.unobserve(update_plot, names='value')
    xlim_slider.max = n_valid
    xlim_slider.value = (0, n_valid)
    xlim_slider.observe(update_plot, names='value')

  def _compute_visible_state_ylim():
    visible_indices = [i for i, cb in enumerate(state_checkboxes) if cb.value]
    if not visible_indices or not per_state_limits:
      return (0.0, 1.0)
    visible_limits = [
        per_state_limits[i]
        for i in visible_indices
        if i < len(per_state_limits)
    ]
    if not visible_limits:
      return (0.0, 1.0)
    new_ymin = min(lim[0] for lim in visible_limits)
    new_ymax = max(lim[1] for lim in visible_limits)
    if new_ymax <= new_ymin:
      new_ymax = new_ymin + 1.0
    return (float(new_ymin), float(new_ymax))

  def _rescale_ylim_for_visible_states():
    nonlocal y_span
    new_ymin, new_ymax = _compute_visible_state_ylim()
    y_span = max(float(new_ymax - new_ymin), 1e-3)
    ylim_slider.unobserve(update_plot, names='value')
    if new_ymin < ylim_slider.min:
      ylim_slider.min = float(new_ymin)
    if new_ymax > ylim_slider.max:
      ylim_slider.max = float(new_ymax)
    ylim_slider.value = [float(new_ymin), float(new_ymax)]  # pyrefly: ignore[bad-argument-type]
    ylim_slider.min = float(new_ymin)
    ylim_slider.max = float(new_ymax)
    ylim_slider.step = (
        round(y_span / _NUM_SLIDER_STEPS, _SLIDER_STEP_DECIMALS) or 1e-3
    )
    ylim_readout.value = f'{new_ymin:.3g} – {new_ymax:.3g}'
    ylim_slider.observe(update_plot, names='value')

  def on_state_checkbox_changed(change):
    if change.get('name') != 'value':
      return
    _rescale_ylim_for_visible_states()
    update_plot()

  def update_plot(*_):
    current_reparam = np.array([s.value for s in sliders])
    if len(current_reparam) < n_params:
      full_reparam = np.median(reparam_params_avg, axis=0)
      full_reparam[:n_active] = current_reparam
      current_reparam = full_reparam

    current_raw_params = transforms.get_raw_params(current_reparam, prog_info)
    selected_sess = sessions[session_dropdown.value]
    y_min, y_max = ylim_slider.value
    ylim_readout.value = f'{y_min:.3g} – {y_max:.3g}'
    if y_max <= y_min:
      y_max = y_min + max(y_span * 1e-3, 1e-3)
    zoomed_ylim = (float(y_min), float(y_max))
    x_min, x_max = xlim_slider.value
    xlim = (int(x_min), int(max(x_max, x_min + 1)))
    visible_states = [cb.value for cb in state_checkboxes]
    with out:
      out.clear_output(wait=True)
      fig, _ = plotting.plot_synthetic_timeseries_for_spec(
          model_fun=model_fun,
          spec=spec,
          params=current_raw_params,
          session=selected_sess,
          prog_info=prog_info,
          state_ylim=zoomed_ylim,
          xlim=xlim,
          visible_states=visible_states,
          program_name=program_name,
      )
      if fig is not None:
        display.display(fig)
        plt.close(fig)

  def _set_slider_values(new_values):
    for s in sliders:
      s.unobserve(update_plot, names='value')
    for i, s in enumerate(sliders):
      s.value = round(float(new_values[i]), 4)
    for s in sliders:
      s.observe(update_plot, names='value')
    update_plot()

  def on_session_changed(change):
    nonlocal current_subject_ind
    if change.get('name') != 'value':
      return
    sess_info = sessions.get(change.get('new'))
    if sess_info is not None:
      _reset_xlim_for_session(sess_info)
    if (
        sess_info
        and sess_info.get('is_real', False)
        and sess_info.get('subject_ind') is not None
    ):
      current_subject_ind = sess_info['subject_ind']
      subj_label = sess_info.get('subject_label', current_subject_ind)
      fit_subj_btn.description = f'Set to Subject {subj_label} Params'
      fit_subj_btn.disabled = False
    update_plot()

  def on_reset_clicked(_):
    _set_slider_values(np.median(reparam_params_avg, axis=0))

  def on_fit_subj_clicked(_):
    if current_subject_ind is not None and current_subject_ind < len(
        reparam_params_avg
    ):
      _set_slider_values(reparam_params_avg[current_subject_ind, :])

  def on_new_real_clicked(_):
    nonlocal current_real_key, current_subject_ind, current_subject_label
    try:
      sampled = _draw_real()
      if not sampled:
        return
      name = sampled['key']
      subject_i = sampled['subject_ind']
      subj_label = sampled.get('subject_label', subject_i)

      if current_real_key is not None and current_real_key in sessions:
        del sessions[current_real_key]

      current_real_key = name
      current_subject_ind = subject_i
      current_subject_label = subj_label
      sessions[name] = sampled['data']
      _reset_xlim_for_session(sampled['data'])

      session_dropdown.unobserve(on_session_changed, names='value')
      session_dropdown.options = list(sessions.keys())
      session_dropdown.value = name
      session_dropdown.observe(on_session_changed, names='value')

      if subject_i is None:
        # No subject index for this dataset, so fitted params cannot be tied
        # to the drawn session.
        fit_subj_btn.description = 'Set to Subject Params'
        fit_subj_btn.disabled = True
        update_plot()
      else:
        fit_subj_btn.description = f'Set to Subject {subj_label} Params'
        fit_subj_btn.disabled = False
        if subject_i < len(reparam_params_avg):
          _set_slider_values(reparam_params_avg[subject_i, :])
        else:
          update_plot()
    except Exception as e:  # pylint: disable=broad-except
      with out:
        print(f'Could not sample new real session: {e}')

  reset_btn.on_click(on_reset_clicked)
  fit_subj_btn.on_click(on_fit_subj_clicked)
  new_real_btn.on_click(on_new_real_clicked)
  session_dropdown.observe(on_session_changed, names='value')
  ylim_slider.observe(update_plot, names='value')
  xlim_slider.observe(update_plot, names='value')

  for slider in sliders:
    slider.observe(update_plot, names='value')
  for cb in state_checkboxes:
    cb.observe(on_state_checkbox_changed, names='value')

  slider_grid = widgets.GridBox(
      sliders,
      layout=widgets.Layout(
          grid_template_columns='repeat(auto-fill, minmax(460px, 1fr))',
          grid_gap='8px',
      ),
  )

  state_checklist = widgets.VBox(
      [widgets.HTML('<b>Agent States:</b>'), *state_checkboxes],
      layout=widgets.Layout(margin='0 0 0 16px'),
  )

  controls = widgets.VBox([
      widgets.HBox([session_dropdown, new_real_btn, fit_subj_btn, reset_btn]),
      widgets.HTML(
          '<b>Parameter Sliders (reparameterized values across fitted'
          ' subjects):</b>'
      ),
      slider_grid,
  ])

  # Vertical Y-range slider and state checklist to the right of the figure,
  # X-range slider below.
  figure_row = widgets.HBox(
      [out, ylim_slider, ylim_readout, state_checklist],
      layout=widgets.Layout(align_items='center'),
  )
  ui = widgets.VBox([controls, figure_row, xlim_slider])
  display.display(ui)
  update_plot()
  return ui
