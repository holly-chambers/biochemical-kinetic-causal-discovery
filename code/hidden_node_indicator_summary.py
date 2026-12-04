"""
Summarise how well inferred networks recover the edges that indicate hidden nodes.

Indicator edges are those present in the ground truth with hidden nodes marginalised
(--hidden_adjmat) but absent from the ground truth of the isolated observed subnetwork
(--isolated_adjmat):
  - instantaneous edges (lag 0), and
  - delayed edges (lag >= --delay_threshold), counted once per (source, target) pair.

Edges are matched to node pairs by the node names parsed from each edge column name.
Instantaneous edges (true and false positives) are counted once per unordered node pair,
and delayed edges (true and false positives) once per (source, target) pair over all
lags >= --delay_threshold. Lag 1 edges are not counted.

Inputs
  - the evaluation results table from process_results.py run with --edgesum, and
  - optionally, random baseline edge summaries written by
    generate_random_edge_summaries.R --save_edgesummaries (--random_base_dir).

Output: one row per --group_cols group with mean/std recall and precision of the
indicator edges, summed TP/FP counts and the proportion of networks with any FP.
"""
import argparse
import os
import re
from pathlib import Path
from typing import Optional, Union

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def generate_tp_rules_from_adjmats(
    isolated_adjmat: Union[str, Path, np.ndarray, pd.DataFrame],
    hidden_adjmat: Union[str, Path, np.ndarray, pd.DataFrame],
    node_names: Optional[Union[list, str, Path]] = None,
    n_layers: Optional[int] = None,
    delay_threshold: int = 2
) -> dict:
    """
    Generate TP_RULES by comparing isolated subnetwork and hidden subnetwork adjacency matrices.
    
    Identifies edges indicating hidden nodes as those present in hidden_adjmat but not in isolated_adjmat.
    - Instantaneous edges: differences in lag 0 block (orientation values 1, 2, -2, or 6)
    - Delayed edges: differences in lag >= delay_threshold blocks
    
    Parameters
    ----------
    isolated_adjmat : str, Path, np.ndarray, or pd.DataFrame
        Path to or array of the isolated subnetwork adjacency matrix (no hidden nodes).
    hidden_adjmat : str, Path, np.ndarray, or pd.DataFrame
        Path to or array of the subnetwork with bulk hidden adjacency matrix.
    node_names : list, str, Path, or None
        Either a list of node names, a path to a CSV file containing node names,
        or None to infer from matrix dimensions (X1, X2, ...).
    n_layers : int or None
        Number of lag layers in the matrices. If None, inferred from matrix dimensions.
    delay_threshold : int
        Minimum lag to consider as "delayed" (default 2, meaning lag >= 2).
    
    Returns
    -------
    dict
        Dictionary with keys:
        - 'instantaneous_cols': list of column names for instantaneous TP edges
        - 'delay_patterns': list of (source, target) tuples for delayed TP edges
        - 'node_names': list of node names used
        - 'n_nodes': number of nodes
        - 'n_layers': number of lag layers
    """
    # Load matrices if paths provided
    def load_matrix(mat):
        if isinstance(mat, (str, Path)):
            path = Path(mat)
            if not path.exists():
                raise FileNotFoundError(f"Matrix file not found: {path}")
            return pd.read_csv(path, header=None, sep=",").values
        elif isinstance(mat, pd.DataFrame):
            return mat.values
        else:
            return np.asarray(mat)
    
    isolated = load_matrix(isolated_adjmat)
    hidden = load_matrix(hidden_adjmat)
    
    # Validate dimensions match
    if isolated.shape != hidden.shape:
        raise ValueError(f"Matrix dimensions must match. Isolated: {isolated.shape}, Hidden: {hidden.shape}")
    
    n_total = isolated.shape[0]
    
    # Load or infer node names
    if node_names is None:
        # Infer from matrix - need to determine n_nodes first
        if n_layers is None:
            # Try common layer counts
            for nl in [3, 2, 4, 5]:
                if n_total % nl == 0:
                    n_layers = nl
                    break
            if n_layers is None:
                n_layers = 1
        n_nodes = n_total // n_layers
        node_names_list = [f"X{i+1}" for i in range(n_nodes)]
    elif isinstance(node_names, (str, Path)):
        path = Path(node_names)
        if not path.exists():
            raise FileNotFoundError(f"Node names file not found: {path}")
        node_names_list = pd.read_csv(path, header=None).iloc[:, 0].tolist()
        n_nodes = len(node_names_list)
        if n_layers is None:
            n_layers = n_total // n_nodes
    else:
        node_names_list = list(node_names)
        n_nodes = len(node_names_list)
        if n_layers is None:
            n_layers = n_total // n_nodes
    
    # Validate
    if n_total != n_nodes * n_layers:
        raise ValueError(f"Matrix size {n_total} != n_nodes ({n_nodes}) * n_layers ({n_layers})")
    
    # Find differences: edges in hidden but not in isolated
    # Edge exists if value != 0
    isolated_edges = (isolated != 0)
    hidden_edges = (hidden != 0)
    new_edges = hidden_edges & ~isolated_edges
    
    instantaneous_cols = []
    delay_patterns = set()
    
    # Process lag 0 block (instantaneous edges)
    lag0_block = new_edges[:n_nodes, :n_nodes]
    for i in range(n_nodes):
        for j in range(n_nodes):
            if lag0_block[i, j]:
                # Create column name (both orderings to match either pattern)
                node_i = node_names_list[i]
                node_j = node_names_list[j]
                # Standard format: nodeA_lag0-nodeB_lag0_ort_inferred
                col1 = f"{node_i}_lag0-{node_j}_lag0_ort_inferred"
                col2 = f"{node_j}_lag0-{node_i}_lag0_ort_inferred"
                instantaneous_cols.append(col1)
                instantaneous_cols.append(col2)
    
    # Remove duplicates while preserving order
    seen = set()
    unique_instantaneous = []
    for col in instantaneous_cols:
        if col not in seen:
            seen.add(col)
            unique_instantaneous.append(col)
    instantaneous_cols = unique_instantaneous
    
    # Process lagged blocks (lag >= delay_threshold)
    for lag in range(delay_threshold, n_layers):
        lag_block = new_edges[lag * n_nodes:(lag + 1) * n_nodes, :n_nodes]
        for i in range(n_nodes):
            for j in range(n_nodes):
                if lag_block[i, j]:
                    source = node_names_list[i]
                    target = node_names_list[j]
                    delay_patterns.add((source, target))
    
    return {
        'instantaneous_cols': instantaneous_cols,
        'delay_patterns': list(delay_patterns),
        'node_names': node_names_list,
        'n_nodes': n_nodes,
        'n_layers': n_layers
    }


_EDGE_COLUMN_PATTERN = re.compile(r'^([^-]+)_lag(\d+)-([^-]+)_lag(\d+)_ort_inferred$')


def parse_edge_column(col):
    """
    Parse an edge column name 'A_lagI-B_lagJ_ort_inferred'.

    Returns (node_a, lag_a, node_b, lag_b), or None if col is not an edge column.
    """
    match = _EDGE_COLUMN_PATTERN.match(col)
    if match is None:
        return None
    return match.group(1), int(match.group(2)), match.group(3), int(match.group(4))


def count_hidden_indicator_edges(row, tp_rules, delay_threshold=2, require_bidirected=False):
    """
    Count true positive and false positive edges for hidden node detection,
    returning actual counts (not just binary) for TP to compute recall/precision.

    Instantaneous edges are counted per unordered node pair; delayed edges are
    counted per (source, target) pair over all lags >= delay_threshold, for both
    TPs and FPs. Lag 1 edges are ignored.

    Returns
    -------
    tuple
        (instantaneous_TP_count, n_expected_instantaneous, instantaneous_FP,
         delay_TP_count, n_expected_delay, delay_FP)
    """
    valid_instantaneous_ort = [6] if require_bidirected else [1, 2, -2, 6]

    # Expected indicator edges: unordered pairs at lag 0, (source, target) pairs at lag >= delay_threshold
    expected_instantaneous = set()
    for col in tp_rules['instantaneous_cols']:
        parsed = parse_edge_column(col)
        if parsed is not None:
            expected_instantaneous.add(frozenset((parsed[0], parsed[2])))
    expected_delay = set(tuple(pattern) for pattern in tp_rules['delay_patterns'])

    detected_instantaneous = set()
    fp_instantaneous = set()
    detected_delay = set()
    fp_delay = set()

    for col in row.index:
        parsed = parse_edge_column(col)
        if parsed is None:
            continue
        val = row[col]
        if pd.isna(val) or val == 0:
            continue
        node_a, lag_a, node_b, lag_b = parsed

        if lag_a == 0 and lag_b == 0:
            if val not in valid_instantaneous_ort:
                continue
            pair = frozenset((node_a, node_b))
            if pair in expected_instantaneous:
                detected_instantaneous.add(pair)
            else:
                fp_instantaneous.add(pair)
        else:
            # Delayed edge: source is the lagged node, target is the lag 0 node
            if lag_b == 0 and lag_a >= delay_threshold:
                pattern = (node_a, node_b)
            elif lag_a == 0 and lag_b >= delay_threshold:
                pattern = (node_b, node_a)
            else:
                continue
            if pattern in expected_delay:
                detected_delay.add(pattern)
            else:
                fp_delay.add(pattern)

    return (len(detected_instantaneous), len(expected_instantaneous), len(fp_instantaneous),
            len(detected_delay), len(expected_delay), len(fp_delay))

def summarize_hidden_indicators(df: pd.DataFrame, group_cols: list, tp_rules: dict,
                                delay_threshold: int = 2, require_bidirected: bool = False):
    """
    Summarize hidden indicator detection with recall and precision metrics.
    """
    df = df.copy()

    results = df.apply(
        lambda row: count_hidden_indicator_edges(row, tp_rules, delay_threshold, require_bidirected),
        axis=1
    )

    df['instantaneous_TP_count'] = [r[0] for r in results]
    df['n_expected_instantaneous'] = [r[1] for r in results]
    df['instantaneous_FP'] = [r[2] for r in results]
    df['delay_TP_count'] = [r[3] for r in results]
    df['n_expected_delay'] = [r[4] for r in results]
    df['delay_FP'] = [r[5] for r in results]

    df['instantaneous_recall'] = df['instantaneous_TP_count'] / df['n_expected_instantaneous'].replace(0, np.nan)
    df['delay_recall'] = df['delay_TP_count'] / df['n_expected_delay'].replace(0, np.nan)

    df['instantaneous_precision'] = df['instantaneous_TP_count'] / (
        df['instantaneous_TP_count'] + df['instantaneous_FP']
    ).replace(0, np.nan)
    df['delay_precision'] = df['delay_TP_count'] / (
        df['delay_TP_count'] + df['delay_FP']
    ).replace(0, np.nan)

    df['total_TP_count'] = df['instantaneous_TP_count'] + df['delay_TP_count']
    df['total_expected'] = df['n_expected_instantaneous'] + df['n_expected_delay']
    df['total_FP'] = df['instantaneous_FP'] + df['delay_FP']

    df['total_recall'] = df['total_TP_count'] / df['total_expected'].replace(0, np.nan)
    df['total_precision'] = df['total_TP_count'] / (
        df['total_TP_count'] + df['total_FP']
    ).replace(0, np.nan)

    df['has_FP'] = (df['instantaneous_FP'] > 0) | (df['delay_FP'] > 0)

    summary = df.groupby(group_cols).agg(
        instantaneous_recall=('instantaneous_recall', 'mean'),
        instantaneous_recall_std=('instantaneous_recall', 'std'),
        delay_recall=('delay_recall', 'mean'),
        delay_recall_std=('delay_recall', 'std'),
        total_recall=('total_recall', 'mean'),
        total_recall_std=('total_recall', 'std'),
        instantaneous_precision=('instantaneous_precision', 'mean'),
        instantaneous_precision_std=('instantaneous_precision', 'std'),
        delay_precision=('delay_precision', 'mean'),
        delay_precision_std=('delay_precision', 'std'),
        total_precision=('total_precision', 'mean'),
        total_precision_std=('total_precision', 'std'),
        instantaneous_TP_count=('instantaneous_TP_count', 'sum'),
        delay_TP_count=('delay_TP_count', 'sum'),
        n_expected_instantaneous=('n_expected_instantaneous', 'first'),
        n_expected_delay=('n_expected_delay', 'first'),
        instantaneous_FP=('instantaneous_FP', 'sum'),
        delay_FP=('delay_FP', 'sum'),
        has_FP=('has_FP', 'mean')
    ).reset_index()

    summary['n_obs'] = df.groupby(group_cols).size().values

    return summary, df

def plot_hidden_node_recall(df, methods, method_labels,
                            n_expected_delay, n_expected_instantaneous, cat_labels=None,
                            title=None, save_path=None, ymax=1.0, performance_metric='recall',
                            show_fp_hatching=False, hide_x_ticks=False, hide_titles=False, ax=None,
                            random_baseline_df=None, show_random_as='line', show_legend=True,
                            random_line_style='--', random_line_color='gray', random_line_alpha=0.7):
    """
    Plot hidden node detection recall or precision with hatching for FP-contaminated observations.
    If ax is provided, the plot is drawn into the area occupied by ax (splitting it into subplots).
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: method, tl, delay_recall, instantaneous_recall, 
        delay_precision, instantaneous_precision, has_FP
    methods : list
        List of method names to plot
    method_labels : list
        Display labels for each method
    n_expected_delay : int
        Number of expected delay edges (for weighting)
    n_expected_instantaneous : int
        Number of expected instantaneous edges (for weighting)
    cat_labels : list, optional
        Labels for delay and instantaneous categories
    title : str, optional
        Figure title
    save_path : str, optional
        Path to save the figure
    ymax : float
        Maximum y-axis value
    performance_metric : str
        'recall' or 'precision'
    show_fp_hatching : bool
        Whether to show hatching for FP-contaminated observations
    hide_x_ticks : bool
        Whether to hide x-axis tick labels
    hide_titles : bool
        Whether to hide subplot titles
    ax : matplotlib.axes.Axes, optional
        Axes to draw into (will be split into subplots)
    random_baseline_df : pd.DataFrame, optional
        DataFrame with random baseline metrics. Should have columns matching df,
        with method names like 'Random_tMIIC', 'Random_LPCMCI/GPDCtorch/k4', etc.
        Used to display random baseline as reference.
    show_random_as : str
        How to display random baseline: 'line' for horizontal dashed lines,
        'bars' for separate bar columns next to real predictions
    show_legend : bool
        Whether to show the legend
    random_line_style : str
        Line style for random baseline lines (default '--')
    random_line_color : str
        Color for random baseline lines (default 'gray')
    random_line_alpha : float
        Alpha transparency for random baseline lines (default 0.7)
    """
    plt.rcParams.update({
        'font.size': 18,
        'axes.titlesize': 34,
        'axes.labelsize': 26,
        'xtick.labelsize': 18,
        'ytick.labelsize': 18,
        'legend.fontsize': 20,
        'legend.title_fontsize': 24
    })
    
    bar_width = 0.25
    spacing = 0.05
    alpha_const = 1.0
    
    palette = sns.color_palette('Dark2', 3)
    bar_colors = [palette[2], palette[1]]  # delay, instantaneous
    random_bar_colors = ['#a6a6a6', '#d9d9d9']  # lighter gray shades for random bars
    
    if not cat_labels:
        cat_labels = ['Delay edges', 'Instantaneous/bidirected edges']
    
    hatch_pattern = '//'
    
    # Total expected for normalization
    total_expected = n_expected_delay + n_expected_instantaneous
    
    # Compute bar widths
    bar_counts = [len(df[df['method'] == m]['tl'].dropna().unique()) for m in methods]
    max_count = max(bar_counts) if bar_counts else 1
    # Ensure minimum width ratio to avoid zero-width subplots
    width_ratios = [max(count / max_count, 0.1) if max_count > 0 else 1 for count in bar_counts]
    
    # Filter out methods with no data (optional - or keep empty subplots)
    valid_indices = [i for i, c in enumerate(bar_counts) if c > 0]
    if not valid_indices:
        print("Warning: No data to plot for any method")
        return None, None
    
    if ax is not None:
        fig = ax.figure
        try:
            sps = ax.get_subplotspec()
            ax.remove()
            gs = gridspec.GridSpecFromSubplotSpec(1, len(methods), 
                                                subplot_spec=sps,
                                                width_ratios=width_ratios)
            axes = [fig.add_subplot(gs[i]) for i in range(len(methods))]
        except AttributeError:
             # Fallback if ax is not a subplot or doesn't have get_subplotspec
            print("Warning: Provided 'ax' does not support get_subplotspec(). Creating new figure.")
            fig = plt.figure(figsize=(20, 8))
            gs = gridspec.GridSpec(1, len(methods), width_ratios=width_ratios, figure=fig)
            axes = [fig.add_subplot(gs[i]) for i in range(len(methods))]
    else:
        fig = plt.figure(figsize=(20, 8))
        gs = gridspec.GridSpec(1, len(methods), width_ratios=width_ratios, figure=fig)
        axes = [fig.add_subplot(gs[i]) for i in range(len(methods))]
    
    # Track if we added random baseline elements (for legend)
    has_random_line = False
    has_random_bars = False
    
    for m_idx, method in enumerate(methods):
        current_ax = axes[m_idx]
        m_df = df[df['method'] == method]
        tl_values = sorted(m_df['tl'].dropna().unique())
        
        # Get random baseline data for this method if available
        random_method_name = f"Random_{method}"
        random_m_df = None
        if random_baseline_df is not None and random_method_name in random_baseline_df['method'].values:
            random_m_df = random_baseline_df[random_baseline_df['method'] == random_method_name]
        
        x_labels = []
        x_positions = []
        
        # Adjust bar width if showing random bars side by side
        if show_random_as == 'bars' and random_m_df is not None and not random_m_df.empty:
            effective_bar_width = bar_width * 0.45
            bar_offset = effective_bar_width / 2 + 0.02
        else:
            effective_bar_width = bar_width
            bar_offset = 0
        
        for j, tl in enumerate(tl_values):
            x_pos = j * (bar_width + spacing)
            x_positions.append(x_pos)
            
            tl_df = m_df[m_df['tl'] == tl]
            if tl_df.empty:
                continue
            
            # Get mean recall values and FP proportion
            if performance_metric == 'recall':
                delay_metric = tl_df['delay_recall'].mean()
                inst_metric = tl_df['instantaneous_recall'].mean()
            else:
                delay_metric = tl_df['delay_precision'].mean()
                inst_metric = tl_df['instantaneous_precision'].mean()

            delay_contrib = delay_metric * (n_expected_delay / total_expected)
            inst_contrib = inst_metric * (n_expected_instantaneous / total_expected)
            
            # Split each bar into "clean" (no FP) and "with FP" portions
            # based on proportion of observations with FPs
            fp_proportion = tl_df['has_FP'].mean()
            clean_frac = 1 - fp_proportion

            # Draw main prediction bars
            main_x_pos = x_pos - bar_offset if show_random_as == 'bars' and random_m_df is not None else x_pos
            bottoms = 0
            for contrib, color in zip([delay_contrib, inst_contrib], bar_colors):
                if show_fp_hatching:
                    # Clean portion (no hatching)
                    clean_height = contrib * clean_frac
                    current_ax.bar(main_x_pos, clean_height, effective_bar_width,
                        color=color, edgecolor='black',
                        alpha=alpha_const, bottom=bottoms)
                    
                    # FP-contaminated portion (with hatching)
                    fp_height = contrib * fp_proportion
                    current_ax.bar(main_x_pos, fp_height, effective_bar_width,
                        color=color, edgecolor='black',
                        alpha=alpha_const, bottom=bottoms + clean_height,
                        hatch=hatch_pattern)
                else:
                    current_ax.bar(main_x_pos, contrib, effective_bar_width,
                        color=color, edgecolor='black',
                        alpha=alpha_const, bottom=bottoms)
                
                bottoms += contrib
            
            # Draw random baseline
            if random_m_df is not None and not random_m_df.empty:
                random_tl_df = random_m_df[random_m_df['tl'] == tl]
                if not random_tl_df.empty:
                    if performance_metric == 'recall':
                        random_delay = random_tl_df['delay_recall'].mean()
                        random_inst = random_tl_df['instantaneous_recall'].mean()
                    else:
                        random_delay = random_tl_df['delay_precision'].mean()
                        random_inst = random_tl_df['instantaneous_precision'].mean()
                    
                    random_delay_contrib = random_delay * (n_expected_delay / total_expected)
                    random_inst_contrib = random_inst * (n_expected_instantaneous / total_expected)
                    random_total = random_delay_contrib + random_inst_contrib
                    
                    if show_random_as == 'line':
                        # Draw horizontal line at random baseline level
                        line_x_start = x_pos - bar_width / 2 - 0.02
                        line_x_end = x_pos + bar_width / 2 + 0.02
                        current_ax.hlines(random_total, line_x_start, line_x_end,
                                         colors=random_line_color, linestyles=random_line_style,
                                         alpha=random_line_alpha, linewidth=2)
                        has_random_line = True
                    
                    elif show_random_as == 'bars':
                        # Draw random baseline bars next to prediction bars
                        random_x_pos = x_pos + bar_offset
                        random_bottoms = 0
                        for contrib, color in zip([random_delay_contrib, random_inst_contrib], random_bar_colors):
                            current_ax.bar(random_x_pos, contrib, effective_bar_width,
                                color=color, edgecolor='black',
                                alpha=0.7, bottom=random_bottoms)
                            random_bottoms += contrib
                        has_random_bars = True
            
            # X-axis label
            exponent = int(np.floor(np.log10(tl)))
            coeff = int(tl / 10**exponent)
            label = rf"${coeff} \times 10^{{{exponent}}}$"
            x_labels.append(label)
        
        current_ax.set_title(method_labels[m_idx])
        current_ax.set_xticks(x_positions)
        current_ax.set_xticklabels(x_labels, rotation=90)
        current_ax.set_ylim(0, ymax)
        
        if not hide_titles:
            current_ax.set_title(method_labels[m_idx])
        else:
            current_ax.set_title('')
        if not hide_x_ticks:
            current_ax.set_xticks(x_positions)
            current_ax.set_xticklabels(x_labels, rotation=90)
        else:
            current_ax.set_xticks([])
            current_ax.set_xticklabels([])

        if m_idx == 0:
            current_ax.set_ylabel('Recall' if performance_metric == 'recall' else 'Precision')

    for ax_i in axes[1:]:
        ax_i.tick_params(labelleft=False)
    
    # Legend
    cat_handles = [mpatches.Patch(color=bar_colors[i], label=cat_labels[i])
                   for i in range(2)]
    
    if show_legend:
        legend_handles = cat_handles.copy()
        
        if show_fp_hatching:
            hatch_handle = mpatches.Patch(facecolor='white', edgecolor='black',
                                        hatch=hatch_pattern, label='Additional FP edges')
            legend_handles.append(hatch_handle)
        
        # Add random baseline to legend
        if has_random_line:
            from matplotlib.lines import Line2D
            random_line_handle = Line2D([0], [0], color=random_line_color, 
                                        linestyle=random_line_style,
                                        alpha=random_line_alpha, linewidth=2,
                                        label='Random baseline')
            legend_handles.append(random_line_handle)
        
        if has_random_bars:
            random_bar_handle = mpatches.Patch(facecolor=random_bar_colors[0], 
                                               edgecolor='black', alpha=0.7,
                                               label='Random baseline')
            legend_handles.append(random_bar_handle)
        
        axes[0].legend(handles=legend_handles,
                      loc='upper left', bbox_to_anchor=(0.0, 1))
    
    if title:
        fig.suptitle(title)
        
    if ax is None:
        fig.supxlabel(r'Number of Samples ($M$)')
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        if save_path:
            plt.savefig(save_path, dpi=500, bbox_inches='tight')
        plt.show()
    elif save_path:
        plt.savefig(save_path, dpi=500, bbox_inches='tight')

    return fig, axes

def load_random_edge_summaries_as_wide(
    base_dir: str,
    model: str,
    lin: str,
    vol: str,
    samprate_str: str,
    exp: int,
    seed: int,
    method: str,
    hidden: str,
    lay: str,
    tl: int,
    n_random: int = 100,
    ext_param: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load random edge summary CSV files and pivot them into wide format
    (one row per random network) matching the format expected by
    summarize_hidden_indicators.

    If ext_param is given, files are read from the ext_param_{ext_param}
    subdirectory (extrinsic noise runs).

    Returns a DataFrame with one row per random network, with columns like
    'X1p_lag0-X3p_lag0_ort_inferred', plus metadata columns.
    """
    tl_str = str(int(tl))

    seed_dir = os.path.join(
        base_dir, model, lin, vol, samprate_str,
        f"exp_{exp}", f"seed_{seed}"
    )
    if ext_param is not None:
        seed_dir = os.path.join(seed_dir, f"ext_param_{ext_param}")
    summary_dir = os.path.join(seed_dir, method, hidden, lay, tl_str)

    # No directory means the method was not run for this configuration (e.g. a
    # trajectory length it was not run on), so skip it without a warning per file
    if not os.path.isdir(summary_dir):
        return pd.DataFrame()

    rows = []
    
    for k in range(1, n_random + 1):
        filepath = os.path.join(summary_dir, f"edge_summary_{exp}_rand{k}.csv")
        if not os.path.exists(filepath):
            print(f"Warning: {filepath} not found, skipping")
            continue
        
        edge_df = pd.read_csv(filepath)
        
        if edge_df.empty:
            # No edges predicted — create an empty row
            row_data = {}
        else:
            # Create the column name: "x-y_ort_inferred" 
            # where x and y are the node names from the edge summary
            row_data = {}
            for _, edge_row in edge_df.iterrows():
                col_name = f"{edge_row['x']}-{edge_row['y']}_ort_inferred"
                row_data[col_name] = edge_row['ort_inferred']
        
        # Add metadata
        row_data['model'] = model
        row_data['method'] = f"Random_{method}"
        row_data['tl'] = tl
        row_data['hidden'] = hidden
        row_data['lay'] = lay
        row_data['exp'] = exp
        row_data['seed'] = seed
        row_data['rand_idx'] = k
        row_data['lin'] = lin
        row_data['vol'] = vol
        row_data['d'] = samprate_str
        
        rows.append(row_data)
    
    if not rows:
        return pd.DataFrame()
    
    wide_df = pd.DataFrame(rows)
    
    # Fill NaN in ort_inferred columns with 0 (no edge)
    ort_cols = [c for c in wide_df.columns if 'ort_inferred' in c]
    wide_df[ort_cols] = wide_df[ort_cols].fillna(0)
    
    return wide_df

def convert_samprate(row):
    return float(row['samprate'].split('_')[1])


# ------------------------------------------------------------------------------
# Script
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description='Summarise recovery of hidden-node indicator edges for inferred networks and (optionally) random baselines')
parser.add_argument('--evaluation_results', required=True,
                    help='CSV written by process_results.py with --edgesum (one row per inferred network, with *_ort_inferred columns)')
parser.add_argument('--isolated_adjmat', required=True,
                    help='Ground-truth adjacency matrix of the isolated observed subnetwork (no hidden nodes)')
parser.add_argument('--hidden_adjmat', required=True,
                    help='Ground-truth adjacency matrix of the observed subnetwork with the hidden nodes marginalised')
parser.add_argument('--node_names', required=True,
                    help='CSV of observed node names (one per line, no header), in adjacency matrix order')
parser.add_argument('--lin', required=True, help='Linearisation directory name, e.g. nonlinear_zeroboundary')
parser.add_argument('--samprates', nargs='+', required=True, help='Sampling-rate directory names, e.g. samp_1e-01')
parser.add_argument('--lay', required=True, help='Layers directory name, e.g. 14_layers_deltat_1')
parser.add_argument('--hidden', required=True, help='Hidden-node directory name, e.g. L_X3')
parser.add_argument('--output', required=True, help='Path to save the summary CSV')
parser.add_argument('--delay_threshold', type=int, default=2, help='Minimum lag for delayed edges (default 2)')
parser.add_argument('--require_bidirected', action='store_true',
                    help='Only count bidirected (6) instantaneous edges as hidden-node indicators')
parser.add_argument('--group_cols', nargs='+', default=['model', 'method', 'tl', 'hidden'],
                    help='Columns to group by in the summary (default: model method tl hidden)')
# Random baseline (optional)
parser.add_argument('--random_base_dir', default=None,
                    help='Base directory of the edge_summary_{exp}_rand{k}.csv files from generate_random_edge_summaries.R '
                         '(--save_edgesummaries). If omitted, no random baseline is included')
parser.add_argument('--model', help='Model directory name (required with --random_base_dir)')
parser.add_argument('--vol', help='Volume directory name, e.g. vol_10000 (required with --random_base_dir)')
parser.add_argument('--methods', nargs='+',
                    help='Method directory names, e.g. tMIIC LPCMCI/GPDCtorch/k4 (required with --random_base_dir)')
parser.add_argument('--tls', nargs='+', type=int, help='Trajectory lengths (required with --random_base_dir)')
parser.add_argument('--exps', nargs='+', type=int, default=[1], help='Experiment numbers (default 1)')
parser.add_argument('--seeds', nargs='+', type=int, default=[1], help='Seeds (default 1)')
parser.add_argument('--ext_param', default=None, help='Extrinsic noise parameter directory suffix, e.g. 1e-02 (optional)')
parser.add_argument('--n_random', type=int, default=100, help='Number of random networks per configuration (default 100)')
parser.add_argument('--random_output', default=None, help='Optional path to save the wide table of random baseline edge summaries')
args = parser.parse_args()

if args.random_base_dir and not (args.model and args.vol and args.methods and args.tls):
    parser.error('--model, --vol, --methods and --tls are required with --random_base_dir')

data = pd.read_csv(args.evaluation_results)

# Load the random baseline edge summaries into the same wide format
if args.random_base_dir:
    all_random_dfs = []
    for method in args.methods:
        for samprate_str in args.samprates:
            for tl in args.tls:
                for exp in args.exps:
                    for seed in args.seeds:
                        random_wide = load_random_edge_summaries_as_wide(
                            base_dir=args.random_base_dir,
                            model=args.model,
                            lin=args.lin,
                            vol=args.vol,
                            samprate_str=samprate_str,
                            exp=exp,
                            seed=seed,
                            method=method,
                            hidden=args.hidden,
                            lay=args.lay,
                            tl=tl,
                            n_random=args.n_random,
                            ext_param=args.ext_param,
                        )
                        if not random_wide.empty:
                            all_random_dfs.append(random_wide)

    if all_random_dfs:
        random_data = pd.concat(all_random_dfs, ignore_index=True)
        print(f"Total random networks loaded: {len(random_data)}")
        print(f"Columns with ort_inferred: {len([c for c in random_data.columns if 'ort_inferred' in c])}")
        if args.random_output:
            random_data.to_csv(args.random_output, index=False)
        data = pd.concat([data, random_data], ignore_index=True)
    else:
        print("Warning: no random edge summaries found; continuing without a random baseline")

data = data.rename(columns={'d': 'samprate'})
data['samprate'] = data.apply(convert_samprate, axis=1)

# A missing edge column means no edge was inferred
ort_cols = data.columns.str.contains('ort_inferred')
data.loc[:, ort_cols] = data.loc[:, ort_cols].fillna(0)

# Generate the indicator-edge rules from the ground-truth adjacency matrices
tp_rules = generate_tp_rules_from_adjmats(
    isolated_adjmat=args.isolated_adjmat,
    hidden_adjmat=args.hidden_adjmat,
    node_names=args.node_names,
    delay_threshold=args.delay_threshold
)

print("Generated TP rules:")
print(f"  Instantaneous cols: {tp_rules['instantaneous_cols']}")
print(f"  Delay patterns: {tp_rules['delay_patterns']}")
print(f"  Node names: {tp_rules['node_names']}")

# Keep only the configuration the TP rules apply to
samprates = [float(s.split('_')[1]) for s in args.samprates]
data_hidden = data[(data['hidden'] == args.hidden)
                   & (data['samprate'].isin(samprates))
                   & (data['lay'] == args.lay)
                   & (data['lin'] == args.lin)].copy()
if data_hidden.empty:
    raise ValueError("No rows match the requested --hidden, --samprates, --lay and --lin")

hidden_results, data_with_counts = summarize_hidden_indicators(
    data_hidden,
    args.group_cols,
    tp_rules,
    delay_threshold=args.delay_threshold,
    require_bidirected=args.require_bidirected
)

hidden_results.to_csv(args.output, index=False)
print(f"Saved hidden indicator summary to {args.output}")
