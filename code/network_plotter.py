import math
import re
from pathlib import Path
from typing import Any, Dict, FrozenSet, Mapping, MutableMapping, Optional, Sequence, Set, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MplPath

# get numpy version info
np_version_info = tuple(int(x) for x in np.__version__.split('.')[:3])

_LAG_PATTERN = re.compile(r"(.*)_lag(\d+)$")
_VALID_EDGE_TYPES = {"P", "TP", "FP"}
_ARROW_STYLE = "-|>"
_DEFAULT_NODE_STYLE = {
    "node_color": "#f8f9fa",
    "edgecolors": "#343a40",
    "linewidths": 1.6,
    "node_size": 900,
}
_DIRECTED_EDGE_STYLE = {
    "arrows": True,
    "arrowstyle": _ARROW_STYLE,
    "arrowsize": 18,
}
_UNDIRECTED_EDGE_STYLE = {
    "arrows": False,
}
_FALSE_NEGATIVE_COLOR = "#6c757d"
_TRUE_POSITIVE_STYLE = "solid"
_FALSE_POSITIVE_STYLE = "solid"
LABEL_POS = 0.5
_SELF_LOOP_SCALE_FACTOR = 0.18
_MIN_SELF_LOOP_SCALE = 0.6
_SELF_LOOP_ZORDER = 6
_SELF_LOOP_LABEL_ZORDER = 7
_SELF_LOOP_BASE_STEP = 0.2
_SELF_LOOP_RADIUS_PAD = 25.0
_SELF_LOOP_SPACING = 15.0
_SELF_LOOP_ARC_SPAN = math.radians(80)
_SELF_LOOP_ORIENTATION_STEP = math.radians(20)
_SELF_LOOP_CLEARANCE = 0
_SELF_LOOP_LABEL_OFFSET = 15.0
_SELF_LOOP_LABEL_STEP = 8.0
_SELF_LOOP_OUTER_SCALE = 0.8
_SELF_LOOP_CTRL_PULL_BASE = 0.6
_SELF_LOOP_CTRL_PULL_STEP = 0.05
_SELF_LOOP_CURVATURE_BASE = 0.68
_SELF_LOOP_CURVATURE_STEP = 0.16
_SELF_LOOP_CURVATURE_MAX = 1.25


def _raise_artist_zorder(artists, zorder: float) -> None:
    if artists is None:
        return
    if isinstance(artists, (list, tuple, set)):
        for artist in artists:
            if hasattr(artist, "set_zorder"):
                artist.set_zorder(zorder)
        return
    if hasattr(artists, "set_zorder"):
        artists.set_zorder(zorder)


def _parse_node_label(label: str) -> Tuple[str, int]:
    match = _LAG_PATTERN.fullmatch(str(label).strip())
    if match:
        base, lag = match.groups()
        return base, int(lag)
    return str(label), 0


def _extract_first(series: MutableMapping[str, Union[float, int, str]], *candidates: str) -> float:
    for key in candidates:
        if key in series and not pd.isna(series[key]):
            return series[key]
    return math.nan


def _format_lag_label(lags: Tuple[int, ...]) -> str:
    if not lags:
        return ""
    unique = sorted(set(int(v) for v in lags if not pd.isna(v)))
    if not unique:
        return ""
    return f"{','.join(str(v) for v in unique)}"


def _load_ground_truth_matrix(
    ground_truth: Optional[Union[str, Path, pd.DataFrame, Sequence, np.ndarray]]
):
    if ground_truth is None:
        return None
    if isinstance(ground_truth, (str, Path)):
        matrix = pd.read_csv(ground_truth, header=None).to_numpy()
    elif isinstance(ground_truth, pd.DataFrame):
        matrix = ground_truth.to_numpy()
    elif isinstance(ground_truth, np.ndarray):
        matrix = ground_truth
    elif isinstance(ground_truth, Sequence):
        matrix = np.array(ground_truth)
    else:
        raise TypeError("ground_truth must be a path, Sequence, numpy array, or DataFrame.")
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Ground truth adjacency matrix must be square.")
    return matrix


def _extract_ground_truth_edges(
    matrix: Optional[np.ndarray],
    node_order: Sequence[str],
) -> Tuple[Dict[Tuple[str, str], Set[int]], Dict[FrozenSet[str], Set[int]]]:
    if matrix is None:
        return {}, {}
    node_list = list(node_order)
    n_nodes = len(node_list)
    if n_nodes == 0:
        raise ValueError("Ground truth comparison requires node positions for at least one node.")
    dim = matrix.shape[0]
    if dim % n_nodes != 0:
        raise ValueError(f"Ground truth matrix size {dim} is incompatible with {n_nodes} nodes.")
    n_lags = dim // n_nodes
    directed: Dict[Tuple[str, str], Set[int]] = {}
    undirected: Dict[FrozenSet[str], Set[int]] = {}
    for lag_idx in range(n_lags):
        block = matrix[lag_idx * n_nodes : (lag_idx + 1) * n_nodes, 0:n_nodes]
        for src_idx, src_node in enumerate(node_list):
            for tgt_idx, tgt_node in enumerate(node_list):
                value = block[src_idx, tgt_idx]
                if pd.isna(value):
                    continue
                code = int(value)
                if code == 0:
                    continue
                if abs(code) == 1:
                    key = frozenset((src_node, tgt_node))
                    undirected.setdefault(key, set()).add(lag_idx)
                elif abs(code) == 6:
                    directed.setdefault((src_node, tgt_node), set()).add(lag_idx)
                    directed.setdefault((tgt_node, src_node), set()).add(lag_idx)
                elif code > 0:
                    directed.setdefault((src_node, tgt_node), set()).add(lag_idx)
                else:
                    directed.setdefault((tgt_node, src_node), set()).add(lag_idx)
    return directed, undirected


def _attach_edge_styling(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        frame["width"] = pd.Series(dtype=float)
        return frame
    info_strength = frame["info_shifted"].abs().fillna(0.0)
    max_strength = info_strength.max()
    if max_strength > 0:
        frame["width"] = 1.6 + 2.4 * (info_strength / max_strength)
    else:
        frame["width"] = 1.6
    return frame


def _color_from_corr(value: float) -> str:
    if pd.isna(value):
        return "#6c757d"
    if value > 0:
        return "#d73027"
    if value < 0:
        return "#4575b4"
    return "#6c757d"


def _assign_colors_by_lag(frame: pd.DataFrame, cmap, norm: Optional[mcolors.Normalize], deltat: Optional[float]=1.0) -> pd.DataFrame:
    if frame.empty:
        frame["color"] = pd.Series(dtype=str)
        return frame
    frame = frame.copy()
    if norm is None:
        frame["color"] = [mcolors.to_hex(cmap(0.5))] * len(frame)
        return frame
    normed = norm(frame["lag"].astype(float))*deltat
    frame["color"] = [mcolors.to_hex(cmap(val)) for val in normed]
    return frame

def _compute_node_margins(
    nodes: Sequence[str],
    style: Mapping[str, Union[float, int, Sequence, np.ndarray]],
) -> Tuple[Dict[str, float], float]:
    nodes = list(nodes)
    default_size = _DEFAULT_NODE_STYLE["node_size"]

    # get border width to add to margin
    linewidth = style.get("linewidths", _DEFAULT_NODE_STYLE.get("linewidths", 1.6))
    if isinstance(linewidth, (list, tuple, np.ndarray)):
        # Take the mean or first element if it's variable, to be safe
        border_pad = float(np.mean(linewidth)) if len(linewidth) > 0 else 1.6
    else:
        border_pad = float(linewidth)

    def _size_to_margin(val: float) -> float:
        val = max(float(val), 1.0)
        # Radius in points = sqrt(Area / pi)
        radius_pts = math.sqrt(val / math.pi)
        # Add half the border width + a tiny visual clearance buffer (1.0)
        return max(radius_pts, 1.0) + (border_pad / 2.0) + 1.0

    size_attr = style.get("node_size", default_size)
    # Handle array of sizes
    if isinstance(size_attr, (list, tuple, np.ndarray)):
        arr = np.asarray(size_attr, dtype=float)
        if arr.size == len(nodes):
            margins = {
                node: _size_to_margin(arr[idx]) if np.isfinite(arr[idx]) else _size_to_margin(default_size)
                for idx, node in enumerate(nodes)
            }
            default_margin = float(np.nanmean(list(margins.values()))) if margins else _size_to_margin(default_size)
            return margins, default_margin
        
        if arr.size > 0:
            fallback_margin = _size_to_margin(float(np.nanmean(arr)))
            return {node: fallback_margin for node in nodes}, fallback_margin
            
    # Handle single scalar size
    fallback_margin = _size_to_margin(float(size_attr) if isinstance(size_attr, (int, float)) else default_size)
    return {node: fallback_margin for node in nodes}, fallback_margin

def _estimate_node_radius_px_from_collection(
    nodes_artist,
    node_name: str,
    positions: Mapping[str, Tuple[float, float]],
    node_order: Sequence[str],
    dpi: float,
) -> Optional[float]:
    """
    Best-effort extraction of the *rendered* node radius in pixels from the PathCollection
    returned by nx.draw_networkx_nodes.

    Matplotlib scatter `s` is area in pt^2. For a circular marker:
      radius_pt = sqrt(s/pi)
      radius_px = radius_pt * dpi / 72
    """
    if nodes_artist is None:
        return None
    try:
        offsets = nodes_artist.get_offsets()
        sizes = nodes_artist.get_sizes()
    except Exception:
        return None
    if offsets is None or sizes is None:
        return None

    try:
        idx = list(node_order).index(node_name)
    except ValueError:
        return None
    if idx < 0 or idx >= len(sizes):
        return None

    s = float(sizes[idx])
    if not np.isfinite(s) or s <= 0:
        return None

    radius_pt = math.sqrt(s / math.pi)
    return radius_pt * (dpi / 72.0)

def _draw_self_loop(
    ax: plt.Axes,
    position: Tuple[float, float],
    color: str,
    width: float,
    curve: float,
    arrowstyle: str,
    show_label: bool,
    label: str,
    radius_scale: float,
    node_margin: float,
    font_size: int = 9,
    linestyle: str = _TRUE_POSITIVE_STYLE,
    alpha: float = 1.0,
    *,
    node_radius_px_override: Optional[float] = None,
) -> None:
    """
    Draw a self-loop anchored on the node perimeter:
      - start ~10 o'clock
      - end ~2 o'clock
    Multiple self-loops are expanded outward to avoid overlap. Node size/linewidth are respected.
    """
    fig = ax.figure
    px_per_pt = fig.dpi / 72.0

    # NOTE: transforms depend on having a renderer; if called before first draw,
    # some values can be misleading. This helps confirm that.
    renderer_ok = fig.canvas is not None and getattr(fig.canvas, "get_renderer", None) is not None
    _self_loop_dbg(f"[self-loop] label={label!r} pos(data)={position} curve={curve} width={width} renderer_ok={renderer_ok}")

    center_px = ax.transData.transform(position)
    _self_loop_dbg(f"[self-loop] center(px)={center_px} dpi={fig.dpi} px_per_pt={px_per_pt}")

    line_width_value = float(width) if width is not None and np.isfinite(width) else 1.6

    # Estimate from node_margin (old path)
    node_margin_pt = float(node_margin) if node_margin is not None and np.isfinite(node_margin) else 10.0
    estimated_node_radius_px = node_margin_pt * px_per_pt

    # Prefer measured rendered radius if provided
    node_radius_px = float(node_radius_px_override) if node_radius_px_override is not None else estimated_node_radius_px

    clearance_px = (_SELF_LOOP_CLEARANCE * px_per_pt) + (0.1 * line_width_value * px_per_pt)
    perimeter_radius_px = node_radius_px + clearance_px

    if _SELF_LOOP_DEBUG:
        _self_loop_dbg(
            "[self-loop] "
            f"estimated_node_radius_px={estimated_node_radius_px:.3f} "
            f"override_node_radius_px={(node_radius_px_override if node_radius_px_override is not None else 'None')} "
            f"used_node_radius_px={node_radius_px:.3f} perimeter_radius_px={perimeter_radius_px:.3f}"
        )

    loop_span = max(abs(float(curve)) if curve is not None else 0.0, _SELF_LOOP_BASE_STEP)
    loop_index = max(int(round(loop_span / _SELF_LOOP_BASE_STEP)) - 1, 0)

    spacing_px = (_SELF_LOOP_SPACING * px_per_pt) * max(float(radius_scale), _MIN_SELF_LOOP_SCALE)
    out_px = loop_index * spacing_px
    _self_loop_dbg(f"[self-loop] loop_span={loop_span:.3f} loop_index={loop_index} spacing_px={spacing_px:.3f} out_px={out_px:.3f}")

    a_start = math.radians(150.0)
    a_end = math.radians(30.0)
    start_vec = np.array([math.cos(a_start), math.sin(a_start)])
    end_vec = np.array([math.cos(a_end), math.sin(a_end)])

    start_px = center_px + start_vec * perimeter_radius_px
    end_px = center_px + end_vec * perimeter_radius_px

    sign = -1.0 if (curve is not None and float(curve) < 0) else 1.0
    up_vec = np.array([0.0, 1.0 * sign])
    right_vec = np.array([1.0, 0.0])

    base_pull_px = (_SELF_LOOP_RADIUS_PAD * px_per_pt) + (perimeter_radius_px * 0.9)
    pull_px = base_pull_px + out_px
    widen_px = (perimeter_radius_px * 0.7) + (0.35 * out_px)

    ctrl1_px = start_px + up_vec * pull_px - right_vec * widen_px
    ctrl2_px = end_px + up_vec * pull_px + right_vec * widen_px

    verts_px = np.vstack([start_px, ctrl1_px, ctrl2_px, end_px])
    verts = ax.transData.inverted().transform(verts_px)

    # Debug sanity checks: start/end should be ~perimeter_radius_px away from center in px space
    d_start = float(np.linalg.norm(start_px - center_px))
    d_end = float(np.linalg.norm(end_px - center_px))
    _self_loop_dbg(
        "[self-loop] "
        f"start(px)={start_px} end(px)={end_px} "
        f"dist_start_px={d_start:.3f} dist_end_px={d_end:.3f} expected~{perimeter_radius_px:.3f}"
    )
    _self_loop_dbg(f"[self-loop] start(data)={tuple(verts[0])} end(data)={tuple(verts[-1])}")

    if _SELF_LOOP_DEBUG_DRAW:
        # markers in DATA coordinates
        ax.plot([position[0]], [position[1]], marker="x", color="black", markersize=6, zorder=10, clip_on=False)
        ax.plot([verts[0][0]], [verts[0][1]], marker="o", color="orange", markersize=4, zorder=10, clip_on=False)  # start
        ax.plot([verts[-1][0]], [verts[-1][1]], marker="o", color="purple", markersize=4, zorder=10, clip_on=False)  # end
        ax.plot([verts[1][0]], [verts[1][1]], marker=".", color="orange", markersize=6, zorder=10, clip_on=False)  # ctrl1
        ax.plot([verts[2][0]], [verts[2][1]], marker=".", color="purple", markersize=6, zorder=10, clip_on=False)  # ctrl2

    path = MplPath(verts, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    patch = FancyArrowPatch(
        path=path,
        linewidth=line_width_value,
        color=color,
        linestyle=linestyle,
        alpha=alpha,
        arrowstyle=arrowstyle,
        mutation_scale=_DIRECTED_EDGE_STYLE.get("arrowsize", 18),
        clip_on=False,
        zorder=_SELF_LOOP_ZORDER,
    )
    ax.add_patch(patch)

    if _SELF_LOOP_DEBUG:
        _self_loop_dbg(
            f"[self-loop] patch.zorder={patch.get_zorder()} patch.clip_on={patch.get_clip_on()} "
            f"ax.patch.zorder={ax.patch.get_zorder()}"
        )

    if show_label and label:
        # Place label above the loop apex region, offset by index to avoid collisions
        label_offset_px = (_SELF_LOOP_LABEL_OFFSET * px_per_pt) + (loop_index * _SELF_LOOP_LABEL_STEP * px_per_pt)
        label_px = center_px + up_vec * (perimeter_radius_px + pull_px + label_offset_px)
        label_pos = ax.transData.inverted().transform(label_px)
        text = ax.text(
            label_pos[0],
            label_pos[1],
            label,
            fontsize=font_size,
            ha="center",
            va="center",
            color=color,
            weight="bold",
        )
        text.set_zorder(_SELF_LOOP_LABEL_ZORDER)

_SELF_LOOP_DEBUG = False          # set True to print debug for every self-loop
_SELF_LOOP_DEBUG_DRAW = False     # set True to draw small markers for anchors/control points

def _self_loop_dbg(msg: str) -> None:
    if _SELF_LOOP_DEBUG:
        print(msg)


def _prepare_edge_records(summary_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    directed_records = []
    undirected_records = []

    for _, row in summary_df.iterrows():
        orientation = row.get("ort_inferred")
        if pd.isna(orientation):
            continue

        orientation = int(orientation)
        x_label = str(row["x"])
        y_label = str(row["y"])

        if orientation in (-2, -6):
            x_label, y_label = y_label, x_label
            orientation = abs(orientation)

        src_base, src_lag = _parse_node_label(x_label)
        tgt_base, tgt_lag = _parse_node_label(y_label)

        lag_value = row.get("lag")
        if pd.isna(lag_value):
            lag_value = max(src_lag - tgt_lag, 0)
        lag_value = int(lag_value)

        info_shifted = _extract_first(row, "info_shifted", "infoShifted")
        partial_corr = _extract_first(row, "partial_correlation", "partialCorrelation")
        edge_type = row["type"]

        record = {
            "lag": lag_value,
            "info_shifted": info_shifted,
            "partial_correlation": partial_corr,
            "edge_type": edge_type,
        }

        if orientation in (2, 6):
            directed_records.append(
                {
                    "source": src_base,
                    "target": tgt_base,
                    **record,
                    "bidirectional": orientation == 6,
                }
            )
        else:
            node_a, node_b = sorted((src_base, tgt_base))
            undirected_records.append(
                {
                    "node_a": node_a,
                    "node_b": node_b,
                    **record,
                }
            )

    if directed_records:
        directed_df = pd.DataFrame(directed_records).pipe(_attach_edge_styling)
        directed_df["lag_label"] = directed_df["lag"].apply(lambda v: f"{int(v)}")
        directed_df["bidirectional"] = directed_df["bidirectional"].fillna(False)
    else:
        directed_df = pd.DataFrame(
            columns=[
                "source",
                "target",
                "lag",
                "info_shifted",
                "partial_correlation",
                "edge_type",
                "width",
                "color",
                "lag_label",
                "bidirectional",
            ]
        )

    if undirected_records:
        undirected_df = pd.DataFrame(undirected_records).pipe(_attach_edge_styling)
        undirected_df["lag_label"] = undirected_df["lag"].apply(lambda v: f"{int(v)}")
    else:
        undirected_df = pd.DataFrame(
            columns=["node_a", "node_b", "lag", "info_shifted", "partial_correlation", "edge_type", "width", "color", "lag_label"]
        )

    return directed_df, undirected_df


def _linspace_offsets(count: int, base_rad: float, alternating: bool = True) -> np.ndarray:
    if count <= 0:
        return np.array([], dtype=float)
    offsets = []
    magnitude = base_rad
    for idx in range(count):
        if alternating:
            sign = 1 if idx % 2 == 0 else -1
            offsets.append(sign * magnitude)
        else:
            offsets.append(magnitude)
        magnitude += base_rad
    return np.array(offsets, dtype=float)


def _pair_curve_sign(key: Union[Tuple[str, ...], str]) -> int:
    parts = key if isinstance(key, tuple) else (key,)
    checksum = sum(ord(ch) for part in parts for ch in str(part))
    return -1 if checksum % 2 else 1


def _compute_arc_offsets(frame: pd.DataFrame, key_cols: Tuple[str, str], base_rad: float) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=float)

    offsets = {}
    for key, group in frame.groupby(list(key_cols), sort=False):
        ordered = group.sort_values("lag", kind="mergesort") if "lag" in group.columns else group
        values = key if isinstance(key, tuple) else (key,)
        is_self_loop = len(values) == 2 and values[0] == values[1]
        curves = _linspace_offsets(len(ordered), base_rad, alternating=not is_self_loop)
        if _pair_curve_sign(key) < 0:
            curves = -curves
        for idx, value in zip(ordered.index, curves):
            offsets[idx] = value
    return pd.Series([offsets[idx] for idx in frame.index], index=frame.index, dtype=float)


def _draw_edge_label(
    ax: plt.Axes,
    src_pos: Tuple[float, float],
    tgt_pos: Tuple[float, float],
    text: str,
    rad: float,
    font_size: int = 9,
) -> None:
    if not text:
        return

    x = src_pos[0] * (1 - LABEL_POS) + tgt_pos[0] * LABEL_POS
    y = src_pos[1] * (1 - LABEL_POS) + tgt_pos[1] * LABEL_POS

    dx = tgt_pos[0] - src_pos[0]
    dy = tgt_pos[1] - src_pos[1]
    dist = math.hypot(dx, dy)
    if dist > 0 and rad:
        curvature = min(abs(rad), 0.6)
        offset = min(curvature * dist * 0.45, 0.9)
        normal_x = -dy / dist
        normal_y = dx / dist
        x += normal_x * (offset if rad >= 0 else -offset)
        y += normal_y * (offset if rad >= 0 else -offset)

    ax.text(x, y, text, fontsize=font_size, ha="center", va="center")


def _coerce_positions(positions: Union[Mapping[str, Tuple[float, float]], pd.DataFrame]) -> Mapping[str, Tuple[float, float]]:
    if isinstance(positions, pd.DataFrame):
        required_cols = {"node", "x", "y"}
        if not required_cols.issubset(positions.columns):
            raise ValueError(f"Position DataFrame must contain columns {required_cols}")
        return {
            str(row["node"]): (float(row["x"]), float(row["y"]))
            for _, row in positions.iterrows()
        }
    coerced = {}
    for key, value in positions.items():
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(f"Position for node '{key}' must be an iterable of length 2.")
        coerced[str(key)] = (float(value[0]), float(value[1]))
    return coerced


def _validate_positions(positions: Mapping[str, Tuple[float, float]], required_nodes: set) -> None:
    missing = required_nodes.difference(positions.keys())
    if missing:
        raise ValueError(f"Missing coordinates for nodes: {', '.join(sorted(missing))}")


def _coerce_node_metrics(
    node_metrics: Optional[Union[pd.DataFrame, Mapping[str, Mapping[str, Union[float, int, str]]]]]
) -> Mapping[str, Mapping[str, Union[float, int, str]]]:
    if node_metrics is None:
        return {}
    if isinstance(node_metrics, pd.DataFrame):
        if "node" not in node_metrics.columns:
            raise ValueError("Node metric table must include a 'node' column.")
        return {
            str(row["node"]): {
                str(col): row[col]
                for col in node_metrics.columns
                if col != "node" and not pd.isna(row[col])
            }
            for _, row in node_metrics.iterrows()
        }
    if isinstance(node_metrics, Mapping):
        coerced = {}
        for node, attrs in node_metrics.items():
            if not isinstance(attrs, Mapping):
                raise ValueError(f"Metrics for node '{node}' must be a mapping.")
            coerced[str(node)] = {str(key): value for key, value in attrs.items() if not pd.isna(value)}
        return coerced
    raise TypeError("node_metrics must be a DataFrame or mapping keyed by node name.")


def _resolve_metric_visuals(
    metrics_map: Mapping[str, Mapping[str, Union[float, int, str]]],
    nodes: Sequence[str],
    metric_bindings: Optional[Mapping[str, Mapping[str, Union[str, Tuple[float, float], float]]]],
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, Any]]]:
    overrides: Dict[str, np.ndarray] = {}
    color_meta: Optional[Dict[str, Any]] = None
    if not metrics_map or not metric_bindings:
        return overrides, color_meta

    nodes = list(nodes)

    # Handle group-based coloring first (takes precedence over metric-based coloring)
    groups_binding = metric_bindings.get("groups")
    if groups_binding:
        group_assignments = groups_binding.get("assignments", {})
        color_map = groups_binding.get("color_map", {})
        fallback_color = groups_binding.get("fallback", _DEFAULT_NODE_STYLE.get("node_color", "#f8f9fa"))
        
        colors = np.array([fallback_color] * len(nodes), dtype=object)
        
        for idx, node in enumerate(nodes):
            node_group = group_assignments.get(node)
            if node_group is not None:
                group_color = color_map.get(node_group, fallback_color)
                colors[idx] = group_color
        
        overrides["node_color"] = colors
        
        # Store metadata for legend
        color_meta = {
            "type": "categorical",
            "groups": group_assignments,
            "color_map": color_map,
            "binding": groups_binding,
        }
        
        # Skip metric-based node_color processing since groups take precedence
        size_binding = metric_bindings.get("node_size")
        if size_binding:
            metric_name = size_binding.get("metric")
            if metric_name:
                raw = np.array([metrics_map.get(node, {}).get(metric_name, np.nan) for node in nodes], dtype=float)
                fallback = float(size_binding.get("fallback", _DEFAULT_NODE_STYLE.get("node_size", 900)))
                sizes = np.full(len(nodes), fallback, dtype=float)
                mask = np.isfinite(raw)
                visual_range = size_binding.get("visual_range", (400.0, 1800.0))
                if len(visual_range) != 2:
                    raise ValueError("visual_range must contain exactly two numeric values.")
                target_min, target_max = map(float, visual_range)
                if mask.any():
                    value_range = size_binding.get("value_range")
                    if value_range is None:
                        source_min = float(np.nanmin(raw[mask]))
                        source_max = float(np.nanmax(raw[mask]))
                    else:
                        if len(value_range) != 2:
                            raise ValueError("value_range must contain exactly two numeric values.")
                        source_min, source_max = map(float, value_range)
                    if source_min > source_max:
                        source_min, source_max = source_max, source_min
                    if math.isclose(source_min, source_max):
                        sizes[mask] = (target_min + target_max) / 2.0
                    else:
                        norm = (raw[mask] - source_min) / (source_max - source_min)
                        sizes[mask] = target_min + norm * (target_max - target_min)
                lower, upper = sorted((target_min, target_max))
                overrides["node_size"] = np.clip(sizes, lower, upper)
        
        return overrides, color_meta

    size_binding = metric_bindings.get("node_size")
    if size_binding:
        metric_name = size_binding.get("metric")
        if metric_name:
            raw = np.array([metrics_map.get(node, {}).get(metric_name, np.nan) for node in nodes], dtype=float)
            fallback = float(size_binding.get("fallback", _DEFAULT_NODE_STYLE.get("node_size", 900)))
            sizes = np.full(len(nodes), fallback, dtype=float)
            mask = np.isfinite(raw)
            visual_range = size_binding.get("visual_range", (400.0, 1800.0))
            if len(visual_range) != 2:
                raise ValueError("visual_range must contain exactly two numeric values.")
            target_min, target_max = map(float, visual_range)
            if mask.any():
                value_range = size_binding.get("value_range")
                if value_range is None:
                    source_min = float(np.nanmin(raw[mask]))
                    source_max = float(np.nanmax(raw[mask]))
                else:
                    if len(value_range) != 2:
                        raise ValueError("value_range must contain exactly two numeric values.")
                    source_min, source_max = map(float, value_range)
                if source_min > source_max:
                    source_min, source_max = source_max, source_min
                if math.isclose(source_min, source_max):
                    sizes[mask] = (target_min + target_max) / 2.0
                else:
                    norm = (raw[mask] - source_min) / (source_max - source_min)
                    sizes[mask] = target_min + norm * (target_max - target_min)
            lower, upper = sorted((target_min, target_max))
            overrides["node_size"] = np.clip(sizes, lower, upper)

    color_binding = metric_bindings.get("node_color")
    if color_binding:
        metric_name = color_binding.get("metric")
        if metric_name:
            raw = np.array([metrics_map.get(node, {}).get(metric_name, np.nan) for node in nodes], dtype=float)
            fallback_color = color_binding.get("fallback", _DEFAULT_NODE_STYLE.get("node_color", "#f8f9fa"))
            missing_color = color_binding.get("missing_color", fallback_color)
            cmap = plt.get_cmap(color_binding.get("cmap", "viridis"))
            colors = np.array([missing_color] * len(nodes), dtype=object)
            mask = np.isfinite(raw)
            log_scale = bool(color_binding.get("log_scale"))
            if log_scale:
                invalid_mask = mask & (raw <= 0)
                if invalid_mask.any():
                    raise ValueError(
                        f"log_scale requires positive values for metric '{metric_name}'."
                    )
                mask &= raw > 0
            norm: Optional[mcolors.Normalize] = None
            if mask.any():
                value_range = color_binding.get("value_range")
                if value_range is None:
                    source_min = float(np.nanmin(raw[mask]))
                    source_max = float(np.nanmax(raw[mask]))
                else:
                    if len(value_range) != 2:
                        raise ValueError("value_range must contain exactly two numeric values.")
                    source_min, source_max = map(float, value_range)
                if log_scale:
                    if source_min > source_max:
                        source_min, source_max = source_max, source_min
                    if source_min <= 0 or source_max <= 0:
                        raise ValueError(
                            f"log_scale requires positive value_range for metric '{metric_name}'."
                        )
                    vmin, vmax = source_min, source_max
                    if math.isclose(vmin, vmax):
                        vmin = max(vmin / 1.2, np.finfo(float).tiny)
                        vmax = vmax * 1.2
                    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
                else:
                    if source_min > source_max:
                        source_min, source_max = source_max, source_min
                    if math.isclose(source_min, source_max):
                        delta = max(abs(source_min) * 0.01, 0.5)
                        norm = mcolors.Normalize(vmin=source_min - delta, vmax=source_max + delta)
                    else:
                        norm = mcolors.Normalize(vmin=source_min, vmax=source_max)
                colors[mask] = [mcolors.to_hex(cmap(norm(val))) for val in raw[mask]]
            overrides["node_color"] = colors
            if norm is not None:
                color_meta = {
                    "type": "continuous",
                    "metric": metric_name,
                    "norm": norm,
                    "cmap": cmap,
                    "binding": color_binding,
                    "log_scale": log_scale,
                }

    return overrides, color_meta


def load_compact_edge_tables(edge_summary: Union[str, Path, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if isinstance(edge_summary, (str, Path)):
        summary_df = pd.read_csv(edge_summary)
    else:
        summary_df = edge_summary.copy()

    if not {"x", "y", "type", "ort_inferred"}.issubset(summary_df.columns):
        raise ValueError("Edge summary must include columns 'x', 'y', 'type', 'ort_inferred'.")

    filtered = summary_df[summary_df["type"].isin(_VALID_EDGE_TYPES)].dropna(subset=["x", "y"])
    return _prepare_edge_records(filtered)


def plot_compact_tmiic_network(
    edge_summary: Union[str, Path, pd.DataFrame],
    node_positions: Union[Mapping[str, Tuple[float, float]], pd.DataFrame],
    figsize: Tuple[float, float] = (10.0, 7.0),
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = None,
    annotate_edges: Optional[bool] = None,
    show_lag_labels: Optional[bool] = None,
    lag_colormap: str = "viridis",
    node_metrics: Optional[Union[pd.DataFrame, Mapping[str, Mapping[str, Union[float, int, str]]]]] = None,
    metric_bindings: Optional[Mapping[str, Mapping[str, Union[str, Tuple[float, float], float]]]] = None,
    ground_truth: Optional[Union[str, Path, pd.DataFrame, Sequence, np.ndarray]] = None,
    compare_to_ground_truth: bool = True,
    line_width: Optional[float] = None,
    edge_color: Optional[str] = None,
    max_lag: Optional[int] = None,
    edge_alpha: Optional[float] = None,
    fn_edge_alpha: float = 0.6,
    fontsize_axes: Optional[int] = 14,
    fontsize_axes_label: Optional[int] = 16,
    fontsize_title: Optional[int] = 18,
    fontsize_node_label: Optional[int] = 12,
    remove_leading_node_char: bool = False,
    remove_trailing_node_char: bool = False,
    legend_bbox_to_anchor: Optional[Tuple[float, float]] = (1.05, 1.0),
    show_colorbar: bool = True,
    colorbar_position: str = "right",
    colorbar_label: Optional[str] = "Lag",
    deltat: Optional[float] = 1.0,
):
    """
    Plots a compact tMIIC network from edge summary data.

    Args:
        edge_summary: Edge summary data (CSV file, DataFrame, or file path).
        node_positions: Node positions (mapping or DataFrame).
        figsize: Figure size (width, height).
        ax: Optional matplotlib Axes object to draw on.
        title: Optional plot title.
        output_path: Optional path to save the generated figure.
        annotate_edges: If True, always show lag labels; overrides show_lag_labels default.
        show_lag_labels: Whether to display lag labels beside edges.
        lag_colormap: Matplotlib colormap name for edge lags.
        node_metrics: Optional per-node metric table or mapping (must include 'node' when DataFrame).
        metric_bindings: Mapping describing how metrics control visuals, e.g.
            {"node_size": {"metric": "timescale", "visual_range": (400, 2000)}}.
            Supports "node_size", "node_color", and "groups" bindings.
            
            For categorical group-based coloring, use "groups":
            {
                "groups": {
                    "assignments": {"node1": "bulk", "node2": "subnetwork", ...},
                    "color_map": {"bulk": "purple", "subnetwork": "orange"},
                    "fallback": "#f8f9fa"
                }
            }
            
            Node color bindings accept a ``log_scale: True`` flag to use logarithmic scaling (positive values only).
            Node size bindings accept a ``legend: False`` flag to hide the node metrics legend.
        ground_truth: Optional time-lagged adjacency matrix (matching the node ordering of
            node_positions) used to flag true/false positives and to overlay false negatives.
        compare_to_ground_truth: If True (default) and ground_truth is provided, visualizes
            TP/FP/FN distinctions. If False, ignores ground_truth for plotting.
        line_width: Optional fixed line width for all edges. If provided, overrides the
            default strength-based width calculation.
        edge_color: Optional fixed color for all edges (e.g. 'black', '#000000'). If provided,
            overrides the default lag-based coloring.
        max_lag: Optional maximum lag value to set the upper bound of the colormap.
            If provided, the colormap will range from 0 to max_lag.
        edge_alpha: Optional transparency value (0.0 to 1.0) for all edges. If provided,
            overrides default alpha logic (which dims false negatives).
        fn_edge_alpha: Transparency value (0.0 to 1.0) for false negative edges (ground truth edges
            missed by prediction). Default is 0.6.
        fontsize_axes_label: Font size for colorbar labels.
        fontsize_title: Font size for the plot title.
        remove_leading_node_char: If True, removes the first character from node labels.
        remove_trailing_node_char: If True, removes the last character from node labels.
        show_colorbar: If True (default), displays the colorbar for edge lags.
        colorbar_position: Position of the colorbar. Supports "right", "left", "top", "bottom".
    """
    directed_edges, undirected_edges = load_compact_edge_tables(edge_summary)
    directed_edges = directed_edges.copy()
    undirected_edges = undirected_edges.copy()
    directed_edges["comparison_status"] = "UN"
    undirected_edges["comparison_status"] = "UN"
    directed_edges["linestyle"] = _TRUE_POSITIVE_STYLE
    undirected_edges["linestyle"] = _TRUE_POSITIVE_STYLE
    positions = _coerce_positions(node_positions)
    graph_nodes = list(positions.keys())

    if compare_to_ground_truth:
        ground_truth_matrix = _load_ground_truth_matrix(ground_truth)
        gt_directed, gt_undirected = _extract_ground_truth_edges(ground_truth_matrix, graph_nodes)
    else:
        gt_directed, gt_undirected = {}, {}

    comparison_counts = None
    if gt_directed or gt_undirected:
        comparison_counts = {
            "directed": {"TP": 0, "FP": 0, "FN": 0},
            "undirected": {"TP": 0, "FP": 0, "FN": 0},
        }
        pred_dir_keys = (
            set(zip(directed_edges["source"], directed_edges["target"]))
            if {"source", "target"}.issubset(directed_edges.columns)
            else set()
        )
        pred_dir_pairs = {frozenset(edge) for edge in pred_dir_keys}
        pred_und_pairs = (
            set(frozenset(pair) for pair in zip(undirected_edges["node_a"], undirected_edges["node_b"]))
            if {"node_a", "node_b"}.issubset(undirected_edges.columns)
            else set()
        )
        for idx, row in directed_edges.iterrows():
            key = (row["source"], row["target"])
            pair = frozenset(key)
            status = "TP" if (key in gt_directed or pair in gt_undirected) else "FP"
            directed_edges.at[idx, "comparison_status"] = status
            directed_edges.at[idx, "linestyle"] = _FALSE_POSITIVE_STYLE if status == "FP" else _TRUE_POSITIVE_STYLE
            comparison_counts["directed"][status] += 1
        for idx, row in undirected_edges.iterrows():
            pair = frozenset((row["node_a"], row["node_b"]))
            status = "TP" if (
                pair in gt_undirected
                or (row["node_a"], row["node_b"]) in gt_directed
                or (row["node_b"], row["node_a"]) in gt_directed
            ) else "FP"
            undirected_edges.at[idx, "comparison_status"] = status
            undirected_edges.at[idx, "linestyle"] = _FALSE_POSITIVE_STYLE if status == "FP" else _TRUE_POSITIVE_STYLE
            comparison_counts["undirected"][status] += 1
        fn_directed_records = []
        covered_directed = {key for key in gt_directed if (key in pred_dir_keys or frozenset(key) in pred_und_pairs)}
        for key, lags in gt_directed.items():
            if key in covered_directed:
                continue
            src, tgt = key
            lag_vals = sorted(lags)
            fn_directed_records.append(
                {
                    "source": src,
                    "target": tgt,
                    "lag": lag_vals[0] if lag_vals else 0,
                    "info_shifted": np.nan,
                    "partial_correlation": np.nan,
                    "edge_type": pd.NA,
                    "width": 1.6,
                    "color": np.nan,
                    "lag_label": _format_lag_label(tuple(lag_vals)),
                    "comparison_status": "FN",
                    "linestyle": _TRUE_POSITIVE_STYLE,
                    "bidirectional": False,
                }
            )
            comparison_counts["directed"]["FN"] += 1
        fn_undirected_records = []
        covered_undirected = {pair for pair in gt_undirected if (pair in pred_und_pairs or pair in pred_dir_pairs)}
        for pair, lags in gt_undirected.items():
            if pair in covered_undirected:
                continue
            node_a, node_b = sorted(pair)
            lag_vals = sorted(lags)
            fn_undirected_records.append(
                {
                    "node_a": node_a,
                    "node_b": node_b,
                    "lag": lag_vals[0] if lag_vals else 0,
                    "info_shifted": np.nan,
                    "partial_correlation": np.nan,
                    "edge_type": pd.NA,
                    "width": 1.6,
                    "color": np.nan,
                    "lag_label": _format_lag_label(tuple(lag_vals)),
                    "comparison_status": "FN",
                    "linestyle": _TRUE_POSITIVE_STYLE,
                }
            )
            comparison_counts["undirected"]["FN"] += 1
        if fn_directed_records:
            directed_edges = pd.concat([directed_edges, pd.DataFrame(fn_directed_records)], ignore_index=True, sort=False)
        if fn_undirected_records:
            undirected_edges = pd.concat([undirected_edges, pd.DataFrame(fn_undirected_records)], ignore_index=True, sort=False)
        if not directed_edges.empty:
            directed_edges["linestyle"] = directed_edges["linestyle"].fillna(_TRUE_POSITIVE_STYLE)
        if not undirected_edges.empty:
            undirected_edges["linestyle"] = undirected_edges["linestyle"].fillna(_TRUE_POSITIVE_STYLE)

    if line_width is not None:
        if not directed_edges.empty:
            directed_edges["width"] = float(line_width)
        if not undirected_edges.empty:
            undirected_edges["width"] = float(line_width)

    cmap = plt.get_cmap(lag_colormap)
    lag_values = []
    if not directed_edges.empty:
        mask = directed_edges["comparison_status"] != "FN"
        lag_values.extend(directed_edges.loc[mask, "lag"].astype(float))
    if not undirected_edges.empty:
        mask = undirected_edges["comparison_status"] != "FN"
        lag_values.extend(undirected_edges.loc[mask, "lag"].astype(float))
    if lag_values:
        lag_min = float(min(lag_values))
        lag_max = float(max(lag_values))
        
        if max_lag is not None:
            upper_bound = float(max_lag)
        elif lag_min == lag_max:
            upper_bound = lag_max + 0.5
        else:
            upper_bound = lag_max
            
        norm = mcolors.Normalize(vmin=0, vmax=upper_bound)
    elif max_lag is not None:
        norm = mcolors.Normalize(vmin=0, vmax=float(max_lag))
    else:
        norm = None

    if not directed_edges.empty:
        directed_edges = directed_edges.assign(
            curve=_compute_arc_offsets(directed_edges, ("source", "target"), base_rad=0.2)
        )
        directed_edges = _assign_colors_by_lag(directed_edges, cmap, norm, deltat)
        if edge_color is not None:
            mask = directed_edges["comparison_status"] != "FN"
            directed_edges.loc[mask, "color"] = edge_color
        fn_mask = directed_edges["comparison_status"] == "FN"
        if fn_mask.any():
            directed_edges.loc[fn_mask, "color"] = _FALSE_NEGATIVE_COLOR
    else:
        directed_edges = directed_edges.assign(curve=pd.Series(dtype=float), color=pd.Series(dtype=str))
    if not undirected_edges.empty:
        undirected_edges = undirected_edges.assign(
            curve=_compute_arc_offsets(undirected_edges, ("node_a", "node_b"), base_rad=0.2)
        )
        undirected_edges = _assign_colors_by_lag(undirected_edges, cmap, norm, deltat)
        if edge_color is not None:
            mask = undirected_edges["comparison_status"] != "FN"
            undirected_edges.loc[mask, "color"] = edge_color
        fn_mask = undirected_edges["comparison_status"] == "FN"
        if fn_mask.any():
            undirected_edges.loc[fn_mask, "color"] = _FALSE_NEGATIVE_COLOR
    else:
        undirected_edges = undirected_edges.assign(curve=pd.Series(dtype=float), color=pd.Series(dtype=str))

    required_nodes: set = set()
    if not directed_edges.empty:
        required_nodes.update(directed_edges["source"])
        required_nodes.update(directed_edges["target"])
    if not undirected_edges.empty:
        required_nodes.update(undirected_edges["node_a"])
        required_nodes.update(undirected_edges["node_b"])
    _validate_positions(positions, required_nodes)

    graph_nodes = sorted(positions.keys())
    metrics_map = _coerce_node_metrics(node_metrics)
    metric_overrides, node_color_meta = _resolve_metric_visuals(metrics_map, graph_nodes, metric_bindings)
    existing_ax = ax is not None
    fig, ax = (ax.figure, ax) if existing_ax else plt.subplots(figsize=figsize)

    node_style = dict(_DEFAULT_NODE_STYLE)
    for key, value in metric_overrides.items():
        node_style[key] = list(value) if key == "node_color" else value
    coords = np.array(list(positions.values()))
    if coords.size:
        if np_version_info[0] >= 2:
            layout_extent = np.ptp(coords, axis=0).max()
        else:
            layout_extent = max(coords[:, 0].ptp(), coords[:, 1].ptp(), 1.0)
    else:
        layout_extent = 1.0
    loop_scale = max(layout_extent * _SELF_LOOP_SCALE_FACTOR, _MIN_SELF_LOOP_SCALE)
    node_margins, default_margin = _compute_node_margins(graph_nodes, node_style)
    # IMPORTANT: capture returned artist
    nodes_artist = nx.draw_networkx_nodes(
        nx.DiGraph(),
        positions,
        nodelist=graph_nodes,
        ax=ax,
        **node_style,
    )

    # Force update of limits based on node positions.
    # NetworkX usually does this, but explicit update ensures self-loop
    # pixel calculations use the correct data-to-pixel ratio immediately.
    if len(positions) > 0:
        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        ax.update_datalim(np.column_stack([xs, ys]))
        ax.autoscale_view()

    # If you want to keep nodes below loops, do it on the actual artist we just got
    try:
        nodes_artist.set_zorder(2)
    except Exception:
        pass

    if _SELF_LOOP_DEBUG:
        try:
            sizes = nodes_artist.get_sizes()
            _min = float(np.nanmin(sizes)) if sizes is not None and len(sizes) else float("nan")
            _max = float(np.nanmax(sizes)) if sizes is not None and len(sizes) else float("nan")
            print(f"[nodes] nodes_artist.zorder={nodes_artist.get_zorder()} sizes(pt^2) min={_min:.3f} max={_max:.3f}")
        except Exception:
            print("[nodes] could not inspect nodes_artist")

    labels_map = {}
    for node in graph_nodes:
        lbl = str(node)
        if remove_leading_node_char and len(lbl) > 0:
            lbl = lbl[1:]
        if remove_trailing_node_char and len(lbl) > 0:
            lbl = lbl[:-1]
        labels_map[node] = lbl

    nx.draw_networkx_labels(
        nx.DiGraph(),
        positions,
        labels=labels_map,
        font_size=fontsize_node_label,
        font_weight="bold",
        ax=ax,
    )

    # Move layout-affecting calls (title, colorbars, tight_layout) BEFORE drawing self-loops.
    # This ensures the axes transform is stable and final when we calculate pixel-based loop geometry.
    if title:
        ax.set_title(title, fontsize=fontsize_title, pad=15)

    # Move colorbar code after node_color_meta check
    colorbar = None
    node_colorbar = None
    if show_colorbar and norm is not None and edge_color is None:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        
        # Configure colorbar position
        cbar_kwargs = {"fraction": 0.046, "pad": 0.04}
        if colorbar_position == "left":
            cbar_kwargs["location"] = "left"
        elif colorbar_position == "top":
            cbar_kwargs["location"] = "top"
            cbar_kwargs["orientation"] = "horizontal"
        elif colorbar_position == "bottom":
            cbar_kwargs["location"] = "bottom"
            cbar_kwargs["orientation"] = "horizontal"
        # "right" is default, no need to set explicitly
        
        colorbar = fig.colorbar(sm, ax=ax, **cbar_kwargs)
        colorbar.set_label(colorbar_label, fontsize=fontsize_axes_label)
        colorbar.ax.tick_params(labelsize=fontsize_axes)

    # Handle both continuous and categorical node color metadata
    if node_color_meta is not None:
        color_type = node_color_meta.get("type", "continuous")
        
        if color_type == "continuous" and node_color_meta.get("norm") is not None:
            sm_nodes = plt.cm.ScalarMappable(norm=node_color_meta["norm"], cmap=node_color_meta["cmap"])
            sm_nodes.set_array([])
            
            # Adjust pad based on edge colorbar position
            if colorbar is None:
                pad = 0.04
            elif colorbar_position in ("left", "right"):
                pad = 0.12
            else:  # top or bottom
                pad = 0.04
                
            node_colorbar = fig.colorbar(sm_nodes, ax=ax, fraction=0.046, pad=pad)
            binding = node_color_meta.get("binding", {})
            label = binding.get("colorbar_label") or binding.get("label") or node_color_meta.get("metric")
            if label:
                node_colorbar.set_label(label, fontsize=fontsize_axes_label)
            node_colorbar.ax.tick_params(labelsize=fontsize_axes)
        elif color_type == "categorical":
            # Create custom legend for categorical groups
            from matplotlib.patches import Patch
            color_map = node_color_meta.get("color_map", {})
            if color_map and legend_bbox_to_anchor is not None:
                legend_elements = [Patch(facecolor=color, label=group, edgecolor='black') 
                                 for group, color in sorted(color_map.items())]
                ax.legend(handles=legend_elements, loc='upper right', 
                         bbox_to_anchor=legend_bbox_to_anchor, frameon=True)

    ax.set_axis_off()
    if not existing_ax:
        fig.tight_layout()

    if not directed_edges.empty:
        directed_graph = nx.DiGraph()
        directed_graph.add_nodes_from(graph_nodes)
        for _, row in directed_edges.iterrows():
            rad = row["curve"]
            line_style = row.get("linestyle", _TRUE_POSITIVE_STYLE)
            if edge_alpha is not None:
                alpha_val = float(edge_alpha)
            else:
                alpha_val = float(fn_edge_alpha) if row.get("comparison_status") == "FN" else 1.0
            arrowstyle = "<|-|>" if row.get("bidirectional", False) else _ARROW_STYLE
            if row["source"] == row["target"]:
                node_name = row["source"]
                measured_radius_px = _estimate_node_radius_px_from_collection(
                    nodes_artist=nodes_artist,
                    node_name=node_name,
                    positions=positions,
                    node_order=graph_nodes,
                    dpi=fig.dpi,
                )
                if _SELF_LOOP_DEBUG:
                    print(f"[self-loop] node={node_name} measured_radius_px={measured_radius_px}")

                _draw_self_loop(
                    ax=ax,
                    position=positions[node_name],
                    color=row["color"],
                    width=row["width"],
                    curve=rad,
                    arrowstyle=arrowstyle,
                    show_label=show_lag_labels,
                    label=row["lag_label"],
                    radius_scale=loop_scale,
                    node_margin=node_margins.get(node_name, default_margin),
                    linestyle=line_style,
                    alpha=alpha_val,
                    node_radius_px_override=measured_radius_px,
                )
                continue
            src_margin = node_margins.get(row["source"], default_margin)
            tgt_margin = node_margins.get(row["target"], default_margin)
            edge_style = dict(_DIRECTED_EDGE_STYLE)
            edge_style["arrowstyle"] = arrowstyle
            edge_artists = nx.draw_networkx_edges(
                directed_graph,
                positions,
                edgelist=[(row["source"], row["target"])],
                edge_color=[row["color"]],
                width=[row["width"]],
                alpha=alpha_val,
                ax=ax,
                connectionstyle=f"arc3,rad={rad}",
                style=line_style,
                min_source_margin=src_margin,
                min_target_margin=tgt_margin,
                **edge_style,
            )
            _raise_artist_zorder(edge_artists, 1.5)
            if show_lag_labels and row["lag_label"]:
                _draw_edge_label(ax, positions[row["source"]], positions[row["target"]], row["lag_label"], rad)
    if not undirected_edges.empty:
        undirected_graph = nx.Graph()
        undirected_graph.add_nodes_from(graph_nodes)
        for _, row in undirected_edges.iterrows():
            rad = row["curve"]
            line_style = row.get("linestyle", _TRUE_POSITIVE_STYLE)
            if edge_alpha is not None:
                alpha_val = float(edge_alpha)
            else:
                alpha_val = float(fn_edge_alpha) if row.get("comparison_status") == "FN" else 1.0
            if row["node_a"] == row["node_b"]:
                node_name = row["node_a"]
                measured_radius_px = _estimate_node_radius_px_from_collection(
                    nodes_artist=nodes_artist,
                    node_name=node_name,
                    positions=positions,
                    node_order=graph_nodes,
                    dpi=fig.dpi,
                )
                if _SELF_LOOP_DEBUG:
                    print(f"[self-loop] node={node_name} measured_radius_px={measured_radius_px}")

                _draw_self_loop(
                    ax=ax,
                    position=positions[node_name],
                    color=row["color"],
                    width=row["width"],
                    curve=rad,
                    arrowstyle="-",
                    show_label=show_lag_labels,
                    label=row["lag_label"],
                    radius_scale=loop_scale,
                    node_margin=node_margins.get(node_name, default_margin),
                    linestyle=line_style,
                    alpha=alpha_val,
                    node_radius_px_override=measured_radius_px,
                )
                continue
            src_margin = node_margins.get(row["node_a"], default_margin)
            tgt_margin = node_margins.get(row["node_b"], default_margin)
            edge_artists = nx.draw_networkx_edges(
                undirected_graph,
                positions,
                edgelist=[(row["node_a"], row["node_b"])],
                edge_color=[row["color"]],
                width=[row["width"]],
                alpha=alpha_val,
                ax=ax,
                connectionstyle=f"arc3,rad={rad}",
                arrows=_UNDIRECTED_EDGE_STYLE["arrows"],
                style=line_style,
                min_source_margin=src_margin,
                min_target_margin=tgt_margin,
            )
            if show_lag_labels and row["lag_label"]:
                _draw_edge_label(ax, positions[row["node_a"]], positions[row["node_b"]], row["lag_label"], rad)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")

    bindings = metric_bindings or {}
    size_handles = []
    size_labels = []
    size_binding = bindings.get("node_size")
    if size_binding:
        show_size_legend = bool(size_binding.get("legend", True))
        metric_name = size_binding.get("metric")
        if metric_name:
            metric_array = np.array([metrics_map.get(node, {}).get(metric_name, np.nan) for node in graph_nodes], dtype=float)
            finite_mask = np.isfinite(metric_array)
            if finite_mask.any() and show_size_legend:
                visual_range = size_binding.get("visual_range", (400.0, 2000.0))
                if len(visual_range) != 2:
                    raise ValueError("visual_range must contain exactly two numeric values.")
                target_min, target_max = map(float, visual_range)
                if target_min > target_max:
                    target_min, target_max = target_max, target_min
                value_range = size_binding.get("value_range")
                if value_range is None:
                    source_min = float(np.nanmin(metric_array[finite_mask]))
                    source_max = float(np.nanmax(metric_array[finite_mask]))
                else:
                    if len(value_range) != 2:
                        raise ValueError("value_range must contain exactly two numeric values.")
                    source_min, source_max = map(float, value_range)
                if source_min > source_max:
                    source_min, source_max = source_max, source_min
                def _scale_metric(val: float) -> float:
                    if math.isclose(source_min, source_max):
                        return (target_min + target_max) / 2.0
                    norm = (val - source_min) / (source_max - source_min)
                    return target_min + norm * (target_max - target_min)
                reference_vals = np.unique(np.round(np.quantile(metric_array[finite_mask], [0.03, 0.5, 0.97]), 4))
                marker_color = node_style.get("node_color", "#f8f9fa")
                edge_color = node_style.get("edgecolors", "#343a40")
                if isinstance(marker_color, (list, tuple, np.ndarray)):
                    marker_color = marker_color[0]
                if isinstance(edge_color, (list, tuple, np.ndarray)):
                    edge_color = edge_color[0]
                for ref in reference_vals:
                    scaled = _scale_metric(ref)
                    handle = ax.scatter([], [], s=scaled, facecolors=marker_color, edgecolors=edge_color, linewidths=node_style.get("linewidths", 1.6))
                    size_handles.append(handle)
                    size_labels.append(f"{metric_name}={ref}")

    if size_handles:
        legend_handles, legend_labels = ax.get_legend_handles_labels()
        legend_handles.extend(size_handles)
        legend_labels.extend(size_labels)
        ax.legend(legend_handles, legend_labels, bbox_to_anchor=(1.5, 1), loc='upper right')

    result = {
        "figure": fig,
        "ax": ax,
        "directed_edges": directed_edges,
        "undirected_edges": undirected_edges,
        "colorbar": colorbar,
        "node_style": node_style,
    }
    if comparison_counts is not None:
        result["comparison_counts"] = comparison_counts
    if node_colorbar is not None:
        result["node_colorbar"] = node_colorbar
    if node_color_meta is not None:
        result["node_color_metadata"] = node_color_meta
    return result


def plot_compact_from_directory(
    run_directory: Union[str, Path],
    node_positions: Union[Mapping[str, Tuple[float, float]], pd.DataFrame],
    edge_summary_index: int = 1,
    edge_summary_pattern: str = "edge_summary_{index}.csv",
    **plot_kwargs,
):
    """
    Convenience wrapper that locates an edge summary inside a tMIIC run folder and plots it.

    Args:
        run_directory: Folder containing edge summary CSV files.
        node_positions: Mapping or DataFrame with node coordinates.
        edge_summary_index: Numerical suffix for files like edge_summary_1.csv.
        edge_summary_pattern: Glob/template pattern. Use "{index}" for templated names.
        **plot_kwargs: Forwarded to plot_compact_tmiic_network.
    """
    run_dir = Path(run_directory)
    if not run_dir.exists():
        raise FileNotFoundError(f"Directory not found: {run_dir}")

    if "{index}" in edge_summary_pattern:
        candidate = run_dir / edge_summary_pattern.format(index=edge_summary_index)
        matches = [candidate] if candidate.exists() else sorted(
            run_dir.glob(edge_summary_pattern.replace("{index}", "*"))
        )
    else:
        matches = sorted(run_dir.glob(edge_summary_pattern))

    if not matches:
        raise FileNotFoundError(
            f"No edge summary files matching pattern '{edge_summary_pattern}' in {run_dir}"
        )

    edge_summary_path = matches[0]
    return plot_compact_tmiic_network(
        edge_summary=edge_summary_path,
        node_positions=node_positions,
        **plot_kwargs,
    )

def plot_ground_truth_network(
    ground_truth: Union[str, Path, pd.DataFrame, Sequence, np.ndarray],
    node_positions: Union[Mapping[str, Tuple[float, float]], pd.DataFrame],
    **kwargs,
):
    """
    Plots the ground truth network directly by converting the adjacency matrix
    into a synthetic edge summary.

    Args:
        ground_truth: The ground truth adjacency matrix (path, array, or DataFrame).
        node_positions: Node positions mapping. The keys (order) must match the matrix rows/cols.
        **kwargs: Additional arguments passed to plot_compact_tmiic_network.
    """
    positions = _coerce_positions(node_positions)
    # Use insertion order for matrix interpretation
    node_order = list(positions.keys())

    matrix = _load_ground_truth_matrix(ground_truth)
    directed, undirected = _extract_ground_truth_edges(matrix, node_order)

    records = []
    # Directed edges (ort_inferred=2)
    for (src, tgt), lags in directed.items():
        for lag in lags:
            records.append({
                "x": src,
                "y": tgt,
                "lag": lag,
                "type": "P",
                "ort_inferred": 2,
                "info_shifted": 1.0,  # Dummy strength for visualization
                "partial_correlation": 1.0
            })

    # Undirected edges (ort_inferred=1)
    for pair, lags in undirected.items():
        nodes = list(pair)
        if len(nodes) == 1:
            u, v = nodes[0], nodes[0]
        else:
            u, v = nodes[0], nodes[1]

        for lag in lags:
            records.append({
                "x": u,
                "y": v,
                "lag": lag,
                "type": "P",
                "ort_inferred": 1,
                "info_shifted": 1.0,
                "partial_correlation": 1.0
            })

    if not records:
        df = pd.DataFrame(columns=["x", "y", "lag", "type", "ort_inferred", "info_shifted", "partial_correlation"])
    else:
        df = pd.DataFrame(records)

    # Force compare_to_ground_truth=False since we are plotting the GT itself
    kwargs["compare_to_ground_truth"] = False

    return plot_compact_tmiic_network(
        edge_summary=df,
        node_positions=node_positions,
        **kwargs
    )