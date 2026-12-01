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

"""Parameter reparameterization and inversion for the parameter explorer.

Fitted parameters are stored raw, as the optimizer left them, while programs
document their parameters in interpretable units via the `'param_transforms'`
entry of their `program_info`. This module converts between the two.

Nothing here knows about a dataset or a plot: the transforms are a property of
the program, so this module is shared unchanged across every dataset.
"""

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def _is_identity(
    t: Callable[[Any], Any],
    probe: tuple[float, ...] = (-2.5, 0.0, 3.75),
) -> bool:
  """Returns True if `t` appears to be the identity function."""
  try:
    probe_arr = np.array(probe, dtype=float)
    return bool(np.allclose(np.asarray(t(probe_arr), dtype=float), probe_arr))
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _numeric_inverse(
    values: Any,
    t: Callable[[Any], Any],
    bound: float = 60.0,
    n_iter: int = 35,
) -> np.ndarray | float:
  """Inverts a monotonic scalar transform elementwise by bisection.

  Used for transforms that have no closed-form inverse implemented below, such
  as `lambda x: jnp.clip(jax.nn.softplus(x), 0.1, 10.0)` or
  `lambda x: 10 * jax.nn.sigmoid(x)`. Interpretable values that are not
  attainable on `[-bound, bound]` (for instance values outside a clipped
  transform's range) saturate at the corresponding endpoint.

  Args:
    values: Interpretable value(s) to invert.
    t: Monotonic scalar transform, broadcastable over numpy arrays.
    bound: Half-width of the bracket searched for the raw value. 60 brackets
      every transform in use.
    n_iter: Bisection steps.

  Returns:
    Raw parameter value(s), with the same shape as `values`.
  """
  v = np.atleast_1d(np.asarray(values, dtype=float))
  lo = np.full(v.shape, -bound)
  hi = np.full(v.shape, bound)
  increasing = np.asarray(t(hi), dtype=float) >= np.asarray(t(lo), dtype=float)
  for _ in range(n_iter):
    mid = 0.5 * (lo + hi)
    f_mid = np.asarray(t(mid), dtype=float)
    undershoots = np.where(increasing, f_mid < v, f_mid > v)
    lo = np.where(undershoots, mid, lo)
    hi = np.where(undershoots, hi, mid)
  res = 0.5 * (lo + hi)
  return res.reshape(np.shape(values)) if np.shape(values) else float(res[0])


def invert_param_transform(
    val: Any,
    t: Callable[[Any], Any] | None,
) -> np.ndarray | float:
  """Inverts an interpretable transform back to a raw `model_fun` parameter."""
  if t is None:
    return val
  val_arr = np.asarray(val, dtype=float)
  if t is jax.nn.sigmoid:
    val_clipped = np.clip(val_arr, 1e-6, 1.0 - 1e-6)
    res = np.log(val_clipped / (1.0 - val_clipped))
  elif t in (jnp.exp, np.exp):
    val_clipped = np.maximum(val_arr, 1e-6)
    res = np.log(val_clipped)
  elif t in (jnp.abs, np.abs, abs):
    res = np.maximum(val_arr, 0.0)
  elif t is jax.nn.softplus:
    val_clipped = np.maximum(val_arr, 1e-6)
    res = np.where(
        val_clipped > 20.0, val_clipped, np.log(np.expm1(val_clipped))
    )
  elif t in (jnp.tanh, np.tanh):
    val_clipped = np.clip(val_arr, -1.0 + 1e-6, 1.0 - 1e-6)
    res = np.arctanh(val_clipped)
  else:
    # Unknown callable, e.g. a lambda composing a clip, a scale or an offset
    # on top of a standard transform. Check for the identity first, then fall
    # back to numeric inversion, which handles any monotonic transform without
    # needing a closed form.
    if _is_identity(t):
      res = val_arr
    else:
      try:
        res = _numeric_inverse(val_arr, t)
      except Exception as e:  # pylint: disable=broad-exception-caught
        # Returning val_arr here would hand the interpretable value back as if
        # it were raw, and the model would be unrolled with the wrong number.
        raise ValueError(
            f'Could not invert param transform {t!r}; it must be monotonic '
            'and broadcastable over numpy arrays.'
        ) from e
  if np.isscalar(val):
    return float(res)
  return np.asarray(res, dtype=float)


def get_reparameterized_params(
    params: Any,
    prog_info: Mapping[str, Any] | None = None,
) -> np.ndarray:
  """Applies interpretable parameter transforms from `prog_info` to raw params.

  Args:
    params: Array of shape `(n_params,)` or `(n_subjects, n_params)`.
    prog_info: Optional metadata dict with `'param_transforms'`.

  Returns:
    Array of same shape with parameters transformed to interpretable values.

  Raises:
    ValueError: If a transform fails. Leaving the raw value in place would
      label and plot it as though it were the interpretable value.
  """
  params_arr = np.asarray(params, dtype=float)
  if prog_info is None or 'param_transforms' not in prog_info:
    return np.array(params_arr, copy=True)

  transforms = prog_info['param_transforms']
  reparam = np.array(params_arr, copy=True)
  is_1d = reparam.ndim == 1
  n_apply = min(len(reparam) if is_1d else reparam.shape[1], len(transforms))

  for i in range(n_apply):
    t_fn = transforms[i]
    if t_fn is None:
      continue
    try:
      if is_1d:
        reparam[i] = float(t_fn(reparam[i]))
      else:
        try:
          reparam[:, i] = np.asarray(t_fn(reparam[:, i]), dtype=float)
        except Exception:  # pylint: disable=broad-exception-caught
          reparam[:, i] = [float(t_fn(x)) for x in reparam[:, i]]
    except Exception as e:
      raise ValueError(
          f'param_transforms[{i}] ({t_fn!r}) failed on the fitted values for '
          f'parameter {i}.'
      ) from e
  return reparam


def get_raw_params(
    reparam_params: Any,
    prog_info: Mapping[str, Any] | None = None,
) -> np.ndarray:
  """Converts reparameterized parameter values back to raw values for models.

  Args:
    reparam_params: Array of shape `(n_params,)` or `(n_subjects, n_params)`.
    prog_info: Optional metadata dict with `'param_transforms'`.

  Returns:
    Array of same shape with raw parameter values suitable for model execution.
  """
  reparam_arr = np.asarray(reparam_params, dtype=float)
  if prog_info is None or 'param_transforms' not in prog_info:
    return np.array(reparam_arr, copy=True)

  transforms = prog_info['param_transforms']
  raw = np.array(reparam_arr, copy=True)
  is_1d = raw.ndim == 1
  n_apply = min(len(raw) if is_1d else raw.shape[1], len(transforms))

  for i in range(n_apply):
    if is_1d:
      raw[i] = float(invert_param_transform(raw[i], transforms[i]))
    else:
      raw[:, i] = invert_param_transform(raw[:, i], transforms[i])
  return raw
