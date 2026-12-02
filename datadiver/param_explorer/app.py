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

"""Notebook-facing interactive session glue for the parameter explorer.

Supports loading a `NeuroDataset` JSON, a standalone `.py` model file (which
users can edit and reload live inside the widget to explore custom models), and
an optional precomputed fits JSON file.
"""

from collections.abc import Callable
import html
import pathlib
from typing import Any

from datadiver.library import dataset_utils
from datadiver.library import types
from datadiver.param_explorer import explorer
from datadiver.param_explorer import loading
from IPython import display
import ipywidgets as widgets
import pandas as pd


def _extract_uploaded_py_file(upload_value: Any) -> tuple[str, bytes] | None:
  """Extracts `(safe_filename, content_bytes)` from an ipywidgets FileUpload.

  Supports both ipywidgets 7 (`dict` keyed by filename) and ipywidgets 8
  (`tuple`/`list` of file info dicts).

  Args:
    upload_value: Current `value` trait of an `ipywidgets.FileUpload` widget.

  Returns:
    `(filename, bytes)` for the uploaded file, or `None` if empty.
  """
  if not upload_value:
    return None
  if isinstance(upload_value, dict):
    raw_name, info = next(iter(upload_value.items()))
    meta = info.get('metadata', {}) if isinstance(info, dict) else {}
    filename = meta.get('name') or raw_name
    content = info['content']
  else:
    info = upload_value[0]
    filename = info['name']
    content = info['content']
  safe_name = pathlib.Path(str(filename)).name
  return safe_name, bytes(content)


class ExplorerSession:
  """State shared across cells in a parameter explorer notebook.

  Attributes:
    dataset: Loaded `NeuroDataset` containing sessions and task metadata.
    spec: The same `NeuroDataset`, under the name the explorer and plotting
      helpers use for the object that declares `agent_signature`.
    dataset_label: Display label for the dataset.
    model_py_path: Active `.py` model file path.
    model_module: Loaded `LoadedModelModule` from `model_py_path`.
    fits_df: DataFrame of precomputed fitted parameter summaries.
  """

  _program_dd: widgets.Dropdown | None = None
  _model_file_input: widgets.Text | None = None
  _refresh_view: Callable[[str | None], None] | None = None
  _suspend_program_events: bool = False

  def __init__(
      self,
      dataset: types.NeuroDataset,
      model_py_path: str | pathlib.Path,
      *,
      fits_df: pd.DataFrame | None = None,
      dataset_label: str = 'dataset',
  ):
    """Initializes an explorer session from a dataset and model file."""
    self.dataset = dataset
    self.spec = dataset
    self.dataset_label = dataset_label
    self.model_py_path: str | None = str(model_py_path)
    self.model_module = loading.load_model_module_from_file(self.model_py_path)
    self.fits_df = fits_df if fits_df is not None else pd.DataFrame()

    self._program_dd: widgets.Dropdown | None = None
    self._model_file_input: widgets.Text | None = None
    self._upload_btn: widgets.FileUpload | None = None
    self._refresh_view: Callable[[str | None], None] | None = None
    self._suspend_program_events = False

  @classmethod
  def from_files(
      cls,
      dataset_json_path: str | pathlib.Path,
      model_py_path: str | pathlib.Path,
      fits_json_path: str | pathlib.Path | None = None,
      *,
      dataset_label: str | None = None,
  ) -> 'ExplorerSession':
    """Loads dataset JSON, model `.py` file, and optional fits JSON.

    Raises:
      FileNotFoundError: If `fits_json_path` is given but does not exist.
    """
    dataset = dataset_utils.load_dataset_json(dataset_json_path)
    if fits_json_path is not None:
      fits_df = loading.load_fits_json(fits_json_path)
    else:
      fits_df = pd.DataFrame()

    if dataset_label is None:
      stem = pathlib.Path(dataset_json_path).stem
      dataset_label = stem.removesuffix('_train')

    return cls(
        dataset=dataset,
        model_py_path=model_py_path,
        fits_df=fits_df,
        dataset_label=dataset_label,
    )

  def load(self) -> None:
    """Prints summary of loaded dataset, models, and precomputed fits."""
    programs = self.model_module.programs
    fitted = self._fitted_programs()
    n_fitted = sum(1 for _, name in programs if name in fitted)
    print(
        f'Loaded dataset: {self.dataset_label} '
        f'({self.dataset.n_subjects} subjects)'
    )
    print(f'Model file: {self.model_py_path}')
    print(
        f'  {len(programs)} programs available, '
        f'{n_fitted} with precomputed fits.'
    )
    print('  Run the cells below to explore programs.')

  def reload_model_file(
      self,
      new_py_path: str | pathlib.Path | None = None,
      fits_json_path: str | pathlib.Path | None = None,
  ) -> None:
    """Reloads the active `.py` model file (or switches to `new_py_path`).

    When switching to a different model file whose name contains `_models_`
    and no `fits_json_path` is given, also loads the matching `_fits_` JSON
    next to it if one exists (e.g. `<dataset>_models_baseline.py` ->
    `<dataset>_fits_baseline.json`). Otherwise the current fits are kept. If
    the explorer is shown, its program list and pane are refreshed.

    Args:
      new_py_path: Model file to switch to. Defaults to the active file.
      fits_json_path: Fits JSON to load for the model file.

    Raises:
      ValueError: If no model file is configured.
      FileNotFoundError: If the model file or `fits_json_path` does not exist.
    """
    target_path = (
        str(new_py_path) if new_py_path is not None else self.model_py_path
    )
    if target_path is None:
      raise ValueError('No model_py_path configured on ExplorerSession.')
    if fits_json_path is not None and not pathlib.Path(fits_json_path).exists():
      raise FileNotFoundError(f'Fits JSON not found: {fits_json_path}')
    path_changed = target_path != self.model_py_path
    new_module = loading.load_model_module_from_file(target_path)
    model_path = pathlib.Path(target_path)
    new_fits_df = self.fits_df
    if fits_json_path is not None:
      new_fits_df = loading.load_fits_json(fits_json_path)
    elif path_changed and '_models_' in model_path.name:
      inferred_fits = model_path.with_name(
          model_path.name.replace('_models_', '_fits_')
      ).with_suffix('.json')
      if inferred_fits.exists():
        new_fits_df = loading.load_fits_json(inferred_fits)

    self.model_module = new_module
    self.model_py_path = target_path
    self.fits_df = new_fits_df
    if self._model_file_input is not None:
      self._model_file_input.value = target_path

    self._refresh_program_dropdown()

  def show_explorer(self) -> widgets.Widget:
    """Displays the model-file selector, program selector, and explorer UI."""
    program_dd = widgets.Dropdown(
        options=self._program_options(),
        value=self._default_program(),
        description='Program:',
        layout=widgets.Layout(width='540px'),
        style={'description_width': '80px'},
    )
    self._program_dd = program_dd

    model_file_input = widgets.Text(
        value=self.model_py_path or '',
        description='Model File (.py):',
        layout=widgets.Layout(width='480px'),
        style={'description_width': '115px'},
    )
    self._model_file_input = model_file_input

    reload_btn = widgets.Button(
        description='🔄 Reload Model File',
        button_style='primary',
        tooltip='Reload the .py model file (including any custom models added)',
        layout=widgets.Layout(width='170px'),
    )
    upload_btn = widgets.FileUpload(
        accept='.py',
        multiple=False,
        description='Upload .py',
        tooltip='Upload a local .py model file from your computer',
        layout=widgets.Layout(width='140px'),
    )
    self._upload_btn = upload_btn
    status_label = widgets.HTML('')

    dataset_heading = widgets.HTML(
        '<div style="font-size:20px; font-weight:bold; margin-right:16px;">'
        f'Dataset: <code style="font-size:20px;">{self.dataset_label}</code>'
        '</div>'
    )
    plot_out = widgets.Output()

    def refresh_explorer(program_name: str | None) -> None:
      with plot_out:
        plot_out.clear_output(wait=True)
        self._render_explorer(program_name)

    self._refresh_view = refresh_explorer

    def on_program_changed(change):
      if change.get('name') != 'value' or self._suspend_program_events:
        return
      refresh_explorer(program_dd.value)

    def on_reload_clicked(_):
      target_path = model_file_input.value.strip() or None
      try:
        self.reload_model_file(target_path)
        active_name = pathlib.Path(self.model_py_path or '').name
        status_label.value = (
            '<span style="color: #006837; margin-left: 8px;">'
            f'Loaded {len(self.model_module.programs)} model(s) from '
            f'<code>{html.escape(active_name)}</code>.'
            '</span>'
        )
      except Exception as e:  # pylint: disable=broad-except
        status_label.value = (
            '<span style="color: #a50026; margin-left: 8px;">'
            f'Reload failed: {html.escape(str(e))}</span>'
        )

    def on_file_uploaded(change):
      extracted = _extract_uploaded_py_file(change.get('new'))
      if extracted is None:
        return
      safe_name, raw_bytes = extracted
      try:
        target_dir = (
            pathlib.Path(self.model_py_path).parent
            if self.model_py_path
            else pathlib.Path.cwd()
        )
        dest_path = target_dir / safe_name
        dest_path.write_bytes(raw_bytes)
        model_file_input.value = str(dest_path)
        self.reload_model_file(dest_path)
        status_label.value = (
            '<span style="color: #006837; margin-left: 8px;">'
            f'Uploaded &amp; loaded {len(self.model_module.programs)} model(s)'
            f' from <code>{html.escape(safe_name)}</code>.'
            '</span>'
        )
      except Exception as e:  # pylint: disable=broad-except
        status_label.value = (
            '<span style="color: #a50026; margin-left: 8px;">'
            f'Upload failed: {html.escape(str(e))}</span>'
        )
      finally:
        if isinstance(upload_btn.value, dict):
          upload_btn.value.clear()
        else:
          setattr(upload_btn, 'value', ())

    reload_btn.on_click(on_reload_clicked)
    upload_btn.observe(on_file_uploaded, names='value')
    program_dd.observe(on_program_changed, names='value')

    header_rows: list[widgets.Widget] = []
    if getattr(self, 'model_py_path', None):
      header_rows.append(
          widgets.HBox([model_file_input, reload_btn, upload_btn, status_label])
      )
    header_rows.extend([
        widgets.HBox([dataset_heading, program_dd]),
        plot_out,
    ])
    top_ui = widgets.VBox(header_rows)
    display.display(top_ui)
    with plot_out:
      self._render_explorer(program_dd.value)
    return top_ui

  def _refresh_program_dropdown(self) -> None:
    """Rebuilds the program dropdown and re-renders the explorer pane once.

    Keeps the current selection when it is still available. Does nothing until
    `show_explorer` has been called.
    """
    if self._program_dd is None or self._refresh_view is None:
      return
    prev_val = self._program_dd.value
    new_options = self._program_options()
    valid_values = [val for _, val in new_options]
    new_val = prev_val if prev_val in valid_values else self._default_program()
    # Assigning `options` resets the selection, so the change observer is
    # silenced here and the pane is rendered once below.
    self._suspend_program_events = True
    try:
      self._program_dd.options = new_options
      self._program_dd.value = new_val
    finally:
      self._suspend_program_events = False
    self._refresh_view(new_val)

  def _program_options(self) -> list[tuple[str, str]]:
    """Builds `(display_label, program_name)` dropdown options."""
    programs = self.model_module.programs
    fitted = self._fitted_programs()
    options = []
    for label, name in programs:
      suffix = '' if name in fitted else '  [unfitted — using default bounds]'
      options.append((f'{label}{suffix}', name))
    return options

  def _default_program(self) -> str | None:
    """Picks the initial program to select when the widget renders."""
    options = self._program_options()
    if not options:
      return None
    fitted = self._fitted_programs()
    for _, name in options:
      if name in fitted:
        return name
    return options[0][1]

  def _fitted_programs(self) -> set[str]:
    """Returns the set of program names that have fitting results."""
    if self.fits_df.empty or 'program_name' not in self.fits_df.columns:
      return set()
    return set(self.fits_df['program_name'].astype(str))

  def _rows_for_selection(
      self, program_name: str | None
  ) -> pd.DataFrame | None:
    """Returns the fitting-result rows for `program_name`, or None if absent."""
    if not program_name or self.fits_df.empty:
      return None
    rows = self.fits_df[self.fits_df['program_name'] == program_name]
    if rows.empty and 'ref_id' in self.fits_df.columns:
      rows = self.fits_df[self.fits_df['ref_id'] == program_name]
    return None if rows.empty else rows

  def _render_explorer(self, program_name: str | None) -> None:
    """Launches the interactive explorer for one program."""
    if not program_name:
      print('No programs found in the selected model file.')
      return

    model_fun = self.model_module.resolve_model_fun(program_name)
    prog_info = self.model_module.get_program_info(program_name)
    rows = self._rows_for_selection(program_name)
    if rows is not None:
      params_avg = loading.get_full_data_params(rows.iloc[0]['summaries'])
    else:
      params_avg = loading.default_synthetic_params(
          self.model_module, program_name
      )

    explorer.create_interactive_probe_tool(
        program_name=program_name,
        params_avg=params_avg,
        model_fun=model_fun,
        spec=self.spec,
        prog_info=prog_info,
        dataset=self.dataset,
    )

  def _get_program_info(self, program_name: str) -> dict[str, Any] | None:
    """Returns metadata dict for `program_name`."""
    if getattr(self, 'model_module', None) is not None:
      return self.model_module.get_program_info(program_name)
    if hasattr(self.spec, 'get_program_info'):
      return self.spec.get_program_info(program_name)
    return None


def build_param_explorer_from_files(
    dataset_json_path: str | pathlib.Path,
    model_py_path: str | pathlib.Path,
    fits_json_path: str | pathlib.Path | None = None,
    *,
    dataset_label: str | None = None,
) -> ExplorerSession:
  """Builds and loads an `ExplorerSession` from dataset, model, and fits."""
  session = ExplorerSession.from_files(
      dataset_json_path=dataset_json_path,
      model_py_path=model_py_path,
      fits_json_path=fits_json_path,
      dataset_label=dataset_label,
  )
  session.load()
  return session
