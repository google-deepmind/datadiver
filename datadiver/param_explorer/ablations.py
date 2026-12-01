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

"""Automatic ablation visualization and delta analysis for parameter explorer.

Extracts ablated model results from evaluation tables, computes per-subject
likelihood deltas against the unablated reference model, performs paired
statistical tests with False Discovery Rate (FDR) correction, and renders
ablation impact plots with line-level code diffs or concept descriptions.
"""

import ast
import difflib
import re
from typing import Any
import warnings

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def get_unablated_and_ablated(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Splits an evaluation dataframe into unablated and ablated partitions."""
  return (
      df.loc[df['ablation_id'].isnull()].reset_index(drop=True),
      df.loc[~df['ablation_id'].isnull()].reset_index(drop=True),
  )


def get_safe_filename(filename: str) -> str:
  """Sanitizes a string for safe filesystem usage."""
  keepcharacters = (' ', '.', '_')
  return ''.join(
      c for c in filename if c.isalnum() or c in keepcharacters
  ).rstrip()


def get_scores_and_deltas(
    unablated_row: pd.Series,
    ablated_row: pd.Series,
    plot_per_session_deltas: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
  """Extracts paired normalized likelihood scores and per-subject deltas.

  Args:
    unablated_row: Eval row for the unablated reference model.
    ablated_row: Eval row for the ablated variant.
    plot_per_session_deltas: If True and per-session metrics exist, computes
      deltas per session instead of per subject.

  Returns:
    `(unablated_scores, ablated_scores, delta_scores)` arrays, or
    `(None, None, None)` if no overlapping subjects have valid scores.
  """
  u_summaries = unablated_row.get('summaries', {}) or {}
  a_summaries = ablated_row.get('summaries', {}) or {}
  common_keys = u_summaries.keys() & a_summaries.keys()
  if not common_keys:
    return None, None, None

  vals = []
  for key in sorted(common_keys):
    u_item = u_summaries[key]
    a_item = a_summaries[key]
    if not (isinstance(u_item, dict) and isinstance(a_item, dict)):
      continue
    if plot_per_session_deltas:
      if (
          'eval_norm_lik_0_sess' in u_item
          and 'eval_norm_lik_1_sess' in u_item
          and 'eval_norm_lik_0_sess' in a_item
          and 'eval_norm_lik_1_sess' in a_item
      ):
        for v1, v2 in zip(
            u_item['eval_norm_lik_0_sess'], a_item['eval_norm_lik_0_sess']
        ):
          vals.append((float(v1), float(v2), float(v2 - v1)))
        for v1, v2 in zip(
            u_item['eval_norm_lik_1_sess'], a_item['eval_norm_lik_1_sess']
        ):
          vals.append((float(v1), float(v2), float(v2 - v1)))
    else:
      u_val = u_item.get('normalized_likelihood', np.nan)
      a_val = a_item.get('normalized_likelihood', np.nan)
      if not np.isnan(u_val) and not np.isnan(a_val):
        vals.append((float(u_val), float(a_val), float(a_val - u_val)))

  if not vals:
    return None, None, None

  u_scores, a_scores, d_scores = zip(*vals)
  return np.array(u_scores), np.array(a_scores), np.array(d_scores)


def get_normalized_likelihoods(row: pd.Series) -> np.ndarray:
  """Extracts array of normalized likelihoods across subjects."""
  vals = []
  for key in row.get('summaries', {}).keys():
    item = row['summaries'][key]
    if isinstance(item, dict) and 'normalized_likelihood' in item:
      vals.append(item['normalized_likelihood'])
  return np.array(vals)


def significance_indicator(p_value: float) -> str:
  """Returns standard significance asterisks based on p-value."""
  if p_value < 0.0001:
    return '***'
  elif p_value < 0.001:
    return '**'
  elif p_value < 0.01:
    return '*'
  return ''


def extract_formatted_block(
    output_string: str, begin_string: str, end_string: str
) -> str | None:
  """Extracts a formatted text block bounded by begin and end markers."""
  pattern = rf'{re.escape(begin_string)}\n(.*?)\n{re.escape(end_string)}'
  match = re.search(pattern, output_string, re.DOTALL)
  return match.group(1).strip() if match else None


def format_as_delete(text: str) -> tuple[str, dict[str, Any]]:
  """Formats `text` as a strikethrough deletion fragment."""
  return (text, {'strikethrough': True})


def format_as_insert(text: str) -> tuple[str, dict[str, Any]]:
  """Formats `text` as a bold insertion fragment."""
  return (text, {'fontweight': 'bold'})


def format_normally(text: str) -> tuple[str, dict[str, Any]]:
  """Formats `text` as an unstyled fragment."""
  return (text, {})


def text_length(styled_texts: list[tuple[str, dict[str, Any]]]) -> int:
  """Returns the total character count across all fragments in `styled_texts`."""
  return sum(len(text) for text, _ in styled_texts)


def abbreviate_end(
    styled_text: tuple[str, dict[str, Any]], num_chars: int, min_chars: int = 3
) -> list[tuple[str, dict[str, Any]]]:
  """Truncates `styled_text` at the end with a trailing ellipsis."""
  text, style = styled_text
  num_chars = max(num_chars - 3, min_chars)
  if len(text) <= num_chars + 3:
    return [styled_text]
  return [(text[:num_chars], style), ('...', {'color': 'grey'})]


def abbreviate_start(
    styled_text: tuple[str, dict[str, Any]], num_chars: int, min_chars: int = 3
) -> list[tuple[str, dict[str, Any]]]:
  """Truncates `styled_text` at the start with a leading ellipsis."""
  text, style = styled_text
  num_chars = max(num_chars - 3, min_chars)
  if len(text) <= num_chars + 3:
    return [styled_text]
  return [('...', {'color': 'grey'}), (text[-num_chars:], style)]


def abbreviate_middle(
    styled_text: tuple[str, dict[str, Any]], num_chars: int, min_chars: int = 6
) -> list[tuple[str, dict[str, Any]]]:
  """Truncates `styled_text` in the middle with an interior ellipsis."""
  text, style = styled_text
  num_chars = max(num_chars - 3, min_chars)
  if len(text) <= num_chars + 3:
    return [styled_text]
  index = num_chars // 2
  return [
      (text[:index], style),
      ('...', {'color': 'grey'}),
      (text[-index:], style),
  ]


def merge_by_style(
    styled_texts: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
  """Merges adjacent text snippets that share identical formatting styles."""
  if not styled_texts:
    return []
  result = []
  curr_text, prev_style = styled_texts[0]
  for text, style in styled_texts[1:]:
    if style == prev_style:
      curr_text += text
    else:
      result.append((curr_text, prev_style))
      curr_text = text
      prev_style = style
  result.append((curr_text, prev_style))
  return result


def get_abbreviated_diff(
    styled_texts: list[tuple[str, dict[str, Any]]], max_chars: int
) -> list[tuple[str, dict[str, Any]]]:
  """Abbreviates a styled diff text sequence to fit within `max_chars`."""
  if text_length(styled_texts) <= max_chars:
    return styled_texts
  styled_texts = merge_by_style(styled_texts)
  if not styled_texts[-1][1]:
    styled_texts = styled_texts[:-1] + abbreviate_end(
        styled_texts[-1], max_chars - text_length(styled_texts[:-1])
    )
    if text_length(styled_texts) <= max_chars:
      return styled_texts
  if not styled_texts[0][1]:
    styled_texts = (
        abbreviate_start(
            styled_texts[0], max_chars - text_length(styled_texts[1:])
        )
        + styled_texts[1:]
    )
    if text_length(styled_texts) <= max_chars:
      return styled_texts
  i = len(styled_texts) - 2
  while i >= 1:
    if not styled_texts[i][1]:
      styled_texts = (
          styled_texts[:i]
          + abbreviate_middle(
              styled_texts[i],
              max_chars
              - text_length(styled_texts[:i])
              - text_length(styled_texts[i + 1 :]),
          )
          + styled_texts[i + 1 :]
      )
      if text_length(styled_texts) <= max_chars:
        return styled_texts
    i -= 1
  return styled_texts


def get_formatted_diff(
    str1: str, str2: str, max_chars: int = 160
) -> list[tuple[str, dict[str, Any]]]:
  """Computes an abbreviated, styled sequence-matcher diff between two codes."""
  try:
    a_lines = ast.unparse(ast.parse(str1)).split('\n')
    b_lines = ast.unparse(ast.parse(str2)).split('\n')
  except Exception:  # pylint: disable=broad-except
    a_lines = str1.split('\n')
    b_lines = str2.split('\n')

  m = difflib.SequenceMatcher(None, a=a_lines, b=b_lines)
  new_lines = []
  for tag, i1, i2, j1, j2 in m.get_opcodes():
    match tag:
      case 'equal':
        continue
      case 'insert':
        for line in b_lines[j1:j2]:
          new_lines.append(format_as_insert(line))
      case 'delete':
        for line in a_lines[i1:i2]:
          new_lines.append(format_as_delete(line))
      case 'replace':
        for a_line, b_line in zip(a_lines[i1:i2], b_lines[j1:j2]):
          m_char = difflib.SequenceMatcher(None, a=a_line, b=b_line)
          for tag_char, i1_c, i2_c, j1_c, j2_c in m_char.get_opcodes():
            match tag_char:
              case 'equal':
                new_lines.append(format_normally(b_line[j1_c:j2_c]))
              case 'insert':
                new_lines.append(format_as_insert(b_line[j1_c:j2_c]))
              case 'delete':
                new_lines.append(format_as_delete(a_line[i1_c:i2_c]))
              case 'replace':
                new_lines.append(format_as_delete(a_line[i1_c:i2_c]))
                new_lines.append(format_as_insert(b_line[j1_c:j2_c]))
  return get_abbreviated_diff(new_lines, max_chars)


def _match_ref_id(df: pd.DataFrame, ref_id: str) -> pd.DataFrame:
  """Filters a dataframe by `ref_id` matching exact string or embedded ID."""
  if df.empty or 'ref_id' not in df.columns:
    return pd.DataFrame()

  m1 = df['ref_id'] == ref_id
  m2 = df['ref_id'].astype(str) == str(ref_id)
  match_df = df[m1 | m2]
  if not match_df.empty:
    return match_df

  # Extract a numerical ID embedded in ref_id, if present
  # (e.g. 'rat_bandit_123456789_refactored' -> '123456789').
  id_match = re.search(r'\d{8,}', str(ref_id))
  if id_match:
    id_str = id_match.group(0)
    try:
      id_int = int(id_str)
      return df[(df['ref_id'] == id_str) | (df['ref_id'] == id_int)]
    except ValueError:
      return df[df['ref_id'] == id_str]

  return pd.DataFrame()


def _find_ablation_line_number(
    base_source: str,
    ablated_source: str,
    reference_code: str | None = None,
) -> int | None:
  """Finds 1-based line number in `reference_code` modified by ablation."""
  if not base_source or not ablated_source:
    return None

  b_lines = base_source.splitlines()
  a_lines = ablated_source.splitlines()
  matcher = difflib.SequenceMatcher(None, a=b_lines, b=a_lines)

  changed_idx = None
  clean_target = ''
  for tag, i1, i2, _, _ in matcher.get_opcodes():
    if tag == 'equal':
      continue
    changed_idx = i1
    for k in range(i1, min(i2, len(b_lines))):
      candidate = re.sub(
          r'\s*#\s*(?:pyrefly|pylint)\s*:.*$', '', b_lines[k]
      ).strip()
      if candidate:
        changed_idx = k
        clean_target = candidate
        break
    break

  if changed_idx is None:
    return None

  if not reference_code:
    return changed_idx + 1

  ref_lines = reference_code.splitlines()
  if not ref_lines or not clean_target:
    return None

  prefix = clean_target[:40]
  candidates = [
      idx
      for idx, r_line in enumerate(ref_lines)
      if r_line.strip().startswith(prefix)
  ]
  if not candidates:
    # `changed_idx` indexes the raw source, whose numbering differs from the
    # cleaned `reference_code`; emit no label rather than a misleading one.
    return None
  rel_pos = changed_idx / max(1, len(b_lines))
  best_idx = min(
      candidates,
      key=lambda idx: abs((idx / max(1, len(ref_lines))) - rel_pos),
  )
  return best_idx + 1


def _wrap_styled_fragments(
    fragments: list[tuple[str, dict[str, Any]]],
    max_line_length: int,
    continuation_indent: str = '    ',
) -> list[list[tuple[str, dict[str, Any]]]]:
  """Wraps a sequence of `(text, style_dict)` fragments into multiple lines."""
  if max_line_length <= 10:
    max_line_length = 60

  lines: list[list[tuple[str, dict[str, Any]]]] = []
  current_line: list[tuple[str, dict[str, Any]]] = []
  current_len = 0

  def _flush_line() -> None:
    nonlocal current_line, current_len
    if current_line:
      lines.append(merge_by_style(current_line))
    current_line = []
    current_len = 0

  def _start_continuation_line() -> None:
    nonlocal current_line, current_len
    _flush_line()
    if continuation_indent:
      current_line.append((continuation_indent, {}))
      current_len = len(continuation_indent)

  for raw_text, style in fragments:
    if not raw_text:
      continue
    sub_lines = str(raw_text).split('\n')
    for sub_idx, sub_text in enumerate(sub_lines):
      if sub_idx > 0:
        _start_continuation_line()
      # Collapse runs of internal whitespace in single-line code diffs
      text = re.sub(r'[ \t]{2,}', ' ', sub_text)
      while text:
        rem = max_line_length - current_len
        if len(text) <= rem:
          current_line.append((text, dict(style)))
          current_len += len(text)
          break

        # Look for a clean break point within `rem` characters
        split_at = -1
        if rem >= 10:
          window = text[:rem]
          for idx in range(len(window) - 1, 0, -1):
            if window[idx] in (' ', ',', ';', ')', '+', '-', '=', ':'):
              split_at = idx + (0 if window[idx] == ' ' else 1)
              break

        if split_at <= 0:
          # If current_line already has content beyond indent, wrap before
          # this token.
          has_non_indent = any(t.strip() for t, _ in current_line)
          max_rem = max_line_length - len(continuation_indent)
          if has_non_indent and rem < max_rem:
            _start_continuation_line()
            text = text.lstrip(' ')
            continue
          split_at = max(1, rem)

        head = text[:split_at]
        if head:
          current_line.append((head, dict(style)))
          current_len += len(head)
        text = text[split_at:].lstrip(' ')
        if text:
          _start_continuation_line()

  _flush_line()
  return lines or [[('', {})]]


def _render_ablation_chunk_fig(
    chunk: list[dict[str, Any]],
    max_line_length: int,
    shared_xlim: tuple[float, float] | None = None,
) -> plt.Figure:
  """Renders a single page/figure of ablation rows with locked spacing."""
  # 1.0 data unit = 16.5 pt (inter-entry baseline step).
  # line_step_data = 0.56 data units = 9.24 pt (1.32x leading for 7.0pt font).
  line_step_data = 0.56
  curr_y = 0.0
  for idx, d in enumerate(chunk):
    n_lines = max(1, len(d['wrapped_lines']))
    if idx > 0:
      prev_lines = max(1, len(chunk[idx - 1]['wrapped_lines']))
      step = 1.0 + 0.5 * (prev_lines + n_lines - 2) * line_step_data
      curr_y -= step
    d['y_val'] = curr_y
    d['y'] = curr_y * np.ones(len(d['diff']))

  last_n_lines = max(1, len(chunk[-1]['wrapped_lines']))
  first_n_lines = max(1, len(chunk[0]['wrapped_lines']))
  ylim = [
      chunk[-1]['y_val'] - (0.65 + 0.5 * (last_n_lines - 1) * line_step_data),
      chunk[0]['y_val'] + (0.65 + 0.5 * (first_n_lines - 1) * line_step_data),
  ]
  y_span = max(1e-6, ylim[1] - ylim[0])

  total_visual_lines = sum(max(1, len(d['wrapped_lines'])) for d in chunk)
  fig_width = max(8.0, min(14.0, max_line_length * 0.08 + 5.0))
  # 16.5 pt / 72 pt/in = 0.2292 in per data unit, plus 1.1 in for margins/title.
  fig_height = max(2.4, y_span * (16.5 / 72.0) + 1.1)
  fig, ax = plt.subplots(figsize=(fig_width, fig_height))

  xs = np.concatenate([d['x'] for d in chunk])
  ys = np.concatenate([d['y'] for d in chunk])

  cmap = plt.cm.RdBu_r
  bounds = [np.log(0.00001), np.log(0.01), 0.0]
  norm = mcolors.BoundaryNorm(bounds, cmap.N)
  p_values = []
  for d in chunk:
    p_values.extend([d['p_value']] * len(d['x']))
  log_p = np.log(np.clip(np.array(p_values), 1e-10, 1.0))
  colored_points = cmap(norm(log_p))

  ax.plot([0, 0], ylim, color='gray', linestyle='--', linewidth=1)

  rng = np.random.default_rng(0)
  jitter = np.clip(rng.normal(0, 0.06, size=ys.shape), -0.18, 0.18)
  ax.scatter(xs, ys + jitter, c=colored_points, alpha=0.5, s=22)

  for d in chunk:
    y = d['y_val']
    m, s = d['diff_mean'], d['diff_sem']
    ax.errorbar(
        m,
        y,
        xerr=s,
        fmt='o',
        color='black',
        ecolor='gray',
        elinewidth=1.8,
        capsize=2.5,
        markersize=4.5,
    )

  if shared_xlim is not None:
    ax.set_xlim(shared_xlim)

  ax.yaxis.tick_right()
  ax.set_yticks([d['y_val'] for d in chunk])
  ax.set_yticklabels([''] * len(chunk))
  ax.set_ylim(ylim)
  ax.set_xlabel('Δ Normalized Likelihood (Ablated – Full Model)', fontsize=10)

  line_step_axes = line_step_data / y_span
  setattr(ax, '_total_visual_lines', total_visual_lines)
  setattr(ax, '_y_span_data', y_span)

  for plot_data in chunk:
    y_coord = (plot_data['y_val'] - ylim[0]) / y_span
    # Add asterisks significance indicator
    ax.text(
        0.01,
        y_coord,
        significance_indicator(plot_data['p_value']),
        transform=ax.transAxes,
        ha='left',
        va='center',
        fontweight='bold',
    )
    wrapped_lines = plot_data['wrapped_lines']
    n_lines = len(wrapped_lines)
    for line_idx, line_frags in enumerate(wrapped_lines):
      line_y = y_coord + ((n_lines - 1) / 2.0 - line_idx) * line_step_axes
      text_elem = ax.text(1.02, line_y, '', transform=ax.transAxes)
      for j, (s, style_dict) in enumerate(line_frags):
        style_copy = dict(style_dict)
        is_strike = bool(
            style_copy.pop('strikethrough', False)
            or style_copy.get('color') == 'red'
        )
        if is_strike:
          style_copy.pop('color', None)
        if style_copy.get('color') == 'green':
          style_copy.pop('color', None)
          style_copy['fontweight'] = 'bold'

        if j == 0:
          text_elem = ax.text(
              1.02,
              line_y,
              s,
              transform=ax.transAxes,
              ha='left',
              va='center',
              **style_copy,
          )
        else:
          text_elem = ax.annotate(
              s,
              xycoords=text_elem,
              xy=(1, 0),
              verticalalignment='bottom',
              **style_copy,
          )
        setattr(text_elem, '_is_strikethrough', is_strike)

  with warnings.catch_warnings():
    warnings.simplefilter('ignore', UserWarning)
    fig.tight_layout()

  draw_strikethrough_lines(fig, ax)
  return fig


def plot_ablation_performance_pages(
    df_unablated: pd.DataFrame,
    df_ablated: pd.DataFrame,
    ref_id: str,
    deltas: bool = True,
    max_line_length: int = 96,
    max_visual_lines_per_page: int | None = 42,
    reference_code: str | None = None,
) -> list[plt.Figure]:
  """Renders one or more paginated ablation performance figures for a model."""
  unablated_matches = _match_ref_id(df_unablated, ref_id)
  ablated_matches = _match_ref_id(df_ablated, ref_id)
  if unablated_matches.empty or ablated_matches.empty:
    return []

  unablated_row = unablated_matches.iloc[0]
  base_source = unablated_row.get('agent_source', '') or ''
  ref_code_for_lines = reference_code or base_source

  data_to_plot = []
  ablation_methods = ablated_matches.get(
      'ablation_method', pd.Series(dtype=object)
  ).unique()

  for ablation_method in ablation_methods:
    df_method = ablated_matches[
        ablated_matches['ablation_method'] == ablation_method
    ]
    ablation_ids = df_method['ablation_id'].unique()

    for ablation_id in ablation_ids:
      df_id = df_method[df_method['ablation_id'] == ablation_id]
      if df_id.empty:
        continue
      ablated_row = df_id.iloc[0]
      ablated_source = ablated_row.get('agent_source', '') or ''
      line_num = None

      if ablation_method == 'LLM_CONCEPTUAL':
        concept = (
            extract_formatted_block(
                str(ablation_id),
                '<<<<<<< BEGIN REMOVAL IDEA',
                '>>>>>>> END REMOVAL IDEA',
            )
            or ablated_row.get('ablation_concept')
            or str(ablation_id)
        )
        concept = concept.replace(';', '')
        label = [(concept, {'color': 'gray', 'fontsize': 9})]
      else:
        line_num = _find_ablation_line_number(
            base_source, ablated_source, ref_code_for_lines
        )
        source_diff = ablated_row.get('source_diff')
        if base_source and ablated_source:
          label = get_formatted_diff(
              base_source, ablated_source, max_chars=max_line_length * 3
          )
        elif source_diff and isinstance(source_diff, list):
          label = list(source_diff)
        else:
          label = [(str(ablation_id), {})]

        if line_num is not None:
          label = [
              (f'L{line_num}: ', {'color': '#4A5568', 'fontweight': 'bold'}),
              *label,
          ]

      wrapped_lines = _wrap_styled_fragments(label, max_line_length)

      u_scores, a_scores, diff_ = get_scores_and_deltas(
          unablated_row, ablated_row
      )
      if diff_ is None or len(diff_) == 0:
        continue

      diff_mean = float(np.mean(diff_))
      diff_sem = float(stats.sem(diff_)) if len(diff_) > 1 else 0.0
      p_val = 1.0
      if len(diff_) > 1:
        try:
          p_val = float(
              stats.ttest_rel(a_scores, u_scores, alternative='less').pvalue
          )
          if np.isnan(p_val):
            p_val = 1.0
        except Exception:  # pylint: disable=broad-except
          p_val = 1.0

      data_to_plot.append({
          'ablation_method': ablation_method,
          'ablation_id': ablation_id,
          'line_num': line_num if line_num is not None else 10**9,
          'diff': diff_,
          'diff_mean': diff_mean,
          'diff_sem': diff_sem,
          'x': diff_ if deltas else a_scores,
          'p_value': p_val,
          'label': label,
          'wrapped_lines': wrapped_lines,
      })

  if not data_to_plot:
    return []

  data_to_plot.sort(
      key=lambda d: (
          d['line_num'],
          str(d['ablation_method']),
          str(d['ablation_id']),
      )
  )

  p_vals = [d['p_value'] for d in data_to_plot]
  try:
    fdr_corrected = stats.false_discovery_control(p_vals)
    for idx, d in enumerate(data_to_plot):
      d['p_value'] = float(fdr_corrected[idx])
  except Exception:  # pylint: disable=broad-except
    pass

  all_xs = np.concatenate([d['x'] for d in data_to_plot])
  x_min = float(min(np.min(all_xs), 0.0))
  x_max = float(max(np.max(all_xs), 0.0))
  x_pad = max(x_max - x_min, 1e-3) * 0.08
  shared_xlim = (x_min - x_pad, x_max + x_pad)

  chunks: list[list[dict[str, Any]]] = []
  if max_visual_lines_per_page is None or max_visual_lines_per_page <= 0:
    chunks = [data_to_plot]
  else:
    # A4 portrait height (841.9 pt) fits ~38 data units (~42 visual lines) at
    # 16.5 pt per data unit and 9.24 pt per wrapped line.
    max_data_span = max_visual_lines_per_page * 0.88
    curr_chunk: list[dict[str, Any]] = []
    curr_span = 0.0
    for d in data_to_plot:
      row_lines = max(1, len(d['wrapped_lines']))
      row_span = 1.0 + (row_lines - 1) * 0.56
      if curr_chunk and (curr_span + row_span > max_data_span):
        chunks.append(curr_chunk)
        curr_chunk = [d]
        curr_span = row_span
      else:
        curr_chunk.append(d)
        curr_span += row_span
    if curr_chunk:
      chunks.append(curr_chunk)

  return [
      _render_ablation_chunk_fig(
          chunk, max_line_length=max_line_length, shared_xlim=shared_xlim
      )
      for chunk in chunks
  ]


def plot_ablation_performance(
    df_unablated: pd.DataFrame,
    df_ablated: pd.DataFrame,
    ref_id: str,
    deltas: bool = True,
    max_line_length: int = 96,
    show: bool = False,
    reference_code: str | None = None,
) -> plt.Figure | None:
  """Renders the automatic ablation performance impact plot as a figure."""
  figs = plot_ablation_performance_pages(
      df_unablated=df_unablated,
      df_ablated=df_ablated,
      ref_id=ref_id,
      deltas=deltas,
      max_line_length=max_line_length,
      max_visual_lines_per_page=None,
      reference_code=reference_code,
  )
  if not figs:
    return None
  fig = figs[0]

  if show:
    plt.show()

  return fig


def draw_strikethrough_lines(fig: plt.Figure, ax: plt.Axes) -> None:
  """Draws continuous horizontal strikethrough lines over deleted fragments."""
  for line in list(ax.lines):
    if getattr(line, '_is_strikethrough_line', False):
      line.remove()

  fig.canvas.draw()
  renderer = fig.canvas.get_renderer()
  inv = ax.transAxes.inverted()

  for txt in ax.texts:
    if not getattr(txt, '_is_strikethrough', False):
      continue
    if not txt.get_text():
      continue
    bbox = txt.get_window_extent(renderer=renderer).transformed(inv)
    y_mid = 0.5 * (bbox.y0 + bbox.y1)
    (strike_line,) = ax.plot(
        [bbox.x0, bbox.x1],
        [y_mid, y_mid],
        color=txt.get_color(),
        linewidth=0.85,
        transform=ax.transAxes,
        clip_on=False,
        zorder=txt.get_zorder() + 0.1,
    )
    setattr(strike_line, '_is_strikethrough_line', True)
