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

"""Notebook-facing interactive session glue for the parameter explorer.

Supports loading a `NeuroDataset` JSON, a standalone `.py` model file, and an
optional precomputed fits JSON file.
"""

import pathlib
from typing import Any

from datadiver.library import dataset_utils
from datadiver.library import types
from datadiver.param_explorer import explorer
from datadiver.param_explorer import loading
from IPython import display
import ipywidgets as widgets
import pandas as pd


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

  def show_explorer(self) -> widgets.Widget:
    """Displays the program selector and explorer UI."""
    program_dd = widgets.Dropdown(
        options=self._program_options(),
        value=self._default_program(),
        description='Program:',
        layout=widgets.Layout(width='540px'),
        style={'description_width': '80px'},
    )
    self._program_dd = program_dd

    dataset_heading = widgets.HTML(
        '<div style="font-size:20px; font-weight:bold; margin-right:16px;">'
        f'Dataset: <code style="font-size:20px;">{self.dataset_label}</code>'
        '</div>'
    )
    plot_out = widgets.Output()

    def on_program_changed(change):
      if change.get('name') != 'value':
        return
      with plot_out:
        plot_out.clear_output(wait=True)
        self._render_explorer(program_dd.value)

    program_dd.observe(on_program_changed, names='value')

    top_ui = widgets.VBox([
        widgets.HBox([dataset_heading, program_dd]),
        plot_out,
    ])
    display.display(top_ui)
    with plot_out:
      self._render_explorer(program_dd.value)
    return top_ui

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
