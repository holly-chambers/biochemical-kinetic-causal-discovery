import os
import numpy as np
import pandas as pd
import argparse

from tigramite import data_processing as pp

from datetime import datetime

def convert_link_matrix_into_df(method, val_matrix, link_mat, var_names, tau, flatten=False):
    """
    Author: Franck Simon with updates to the list creation, and inclusion of bidirected edges
    """
    
    columns = ["x", "y", "lag", "type", "ort_inferred", "sign", 
               "partial_correlation", "info_cond", "cplx"] if flatten else ["x", "y", "type", "ort_inferred", "sign", 
                                                                            "partial_correlation", "info_cond", "cplx"]
    rows = []

    if val_matrix is None or link_mat is None:
        return pd.DataFrame(columns=columns)
    
    n_vars = link_mat.shape[0]
    for i in range(n_vars):
        for j in range(n_vars):
            for lag in range(tau+1):
                the_link = link_mat[i, j, lag]
                if the_link:
                    if type (the_link) == 'numpy.str_':
                        if the_link.len <= 0:
                            continue
                        
                    sign = '+'
                    correl = max (min (val_matrix[i, j, lag], 1), -1)
                    if correl < 0:
                        sign = '-'
                    one_row = { "type":"P", "info_cond": 1, "cplx":0 }
                    if flatten:
                        one_row["x"] = var_names[i]
                        one_row["y"] = var_names[j] 
                        one_row["lag"] = lag
                    else:
                        one_row["x"] = var_names[i] + "_lag" + str(lag)
                        one_row["y"] = var_names[j] + "_lag0" 
                    one_row["sign"] = sign
                    one_row["partial_correlation"] = str (correl)

                    if method == "PCMCI+" or method == "PC" or method == "LPCMCI":
                        if lag == 0:
                            if i < j: 
                                # add one of the two edges
                                if (the_link == "-->"):
                                    one_row["ort_inferred"] = 2
                                elif (the_link == "o->"):
                                    one_row["ort_inferred"] = 2
                                elif (the_link == "x->"):
                                    one_row["ort_inferred"] = 2
                                elif (the_link == "<--"):
                                    one_row["ort_inferred"] = -2
                                elif (the_link == "<-o"):
                                    one_row["ort_inferred"] = -2
                                elif (the_link == "<-x"):
                                    one_row["ort_inferred"] = -2
                                elif (the_link == "o-o"):
                                    one_row["ort_inferred"] = 1
                                elif (the_link == "x-x"):
                                    one_row["ort_inferred"] = 1
                                elif (the_link == "<->"):
                                    one_row["ort_inferred"] = 6
                                else:
                                    raise ValueError ("Edge from " + str(i) \
                                        + " to " + str(j) + " at lag 0" \
                                        + " has wrong link: " + str (the_link) )
                                rows.append (one_row)
                        else:
                            if (the_link == "-->"):
                                one_row["ort_inferred"] = 2
                            elif (the_link == "<->"):
                                one_row["ort_inferred"] = 6
                            elif (the_link == "o->"):
                                one_row["ort_inferred"] = 2
                            elif (the_link == "x->"):
                                one_row["ort_inferred"] = 2
                            else:
                                raise ValueError ("Edge from " + str (i) \
                                    + " to " + str(j) + " at lag " + str (lag) \
                                    + " has wrong link: " + str (the_link) )
                            rows.append (one_row)
                    else:
                        if lag == 0:
                            if i < j: 
                                # add one of the two contemporanous edges
                                one_row["ort_inferred"] = 1
                                rows.append (one_row)
                        else:
                            one_row["ort_inferred"] = 2
                            rows.append (one_row)
    
    df = pd.DataFrame (rows, columns=columns)
    return df

def link_matrix_to_adjacency_matrix(link_matrix):
    symbol_to_num = {
            '-->': 2,
            '<--': -2,
            'o-o': 1,
            'x-x': 1,
            '<->': 6,
            'o->': 2,
            '<-o': -2,
            'x->': 2,
            '<-x': -2,
            '': 0
        }

    # Extract dimensions
    n_nodes, _, tau = link_matrix.shape

    # Convert the link_matrix to numerical form
    converted_matrix = np.zeros_like(link_matrix, dtype=int)

    for i in range(n_nodes):
        for j in range(n_nodes):
            for t in range(tau):
                converted_matrix[i, j, t] = symbol_to_num[link_matrix[i, j, t]]

    adj_matrix = np.zeros((n_nodes * tau, n_nodes * tau), dtype=int)

    # Fill the left column blocks
    for t in range(tau):
            adj_matrix[t*n_nodes:(t+1)*n_nodes, :n_nodes] = converted_matrix[:, :, t]

    # Fill the top row blocks
    for t in range(1, tau):
        trans_block = converted_matrix[:, :, t].T
        trans_block[trans_block == 2] = -2

        adj_matrix[:n_nodes, t*n_nodes:(t+1)*n_nodes] = trans_block

    return adj_matrix

def calculate_confusion_matrix(test_adjmat, true_adjmat, n_layers):
    # Get dimensions of both matrices
    dim_test = test_adjmat.shape
    dim_true = true_adjmat.shape
    
    # Pad true_adjmat if necessary
    if dim_test[0] > dim_true[0]:
        # Padding rows of zeros to the bottom
        extra = dim_test[0] - dim_true[0]
        zero_matrix_bottom = np.zeros((extra, true_adjmat.shape[1]))
        true_adjmat = np.vstack((true_adjmat, zero_matrix_bottom))
        
        # Padding columns of zeros to the right
        zero_matrix_right = np.zeros((true_adjmat.shape[0], extra))
        true_adjmat = np.hstack((true_adjmat, zero_matrix_right))

    # Initialize counters
    tp = tn = fp = fn = mo = 0

    # Get the number of nodes
    num_nodes = test_adjmat.shape[0]
    
    # Iterate through rows
    for i in range(num_nodes // n_layers):
        for j in range(i, num_nodes):
            if test_adjmat[i, j] == true_adjmat[i, j]:
                if true_adjmat[i, j] != 0:
                    tp += 1
                else:
                    tn += 1
            else:
                if true_adjmat[i, j] != 0:
                    if test_adjmat[i, j] != 0:
                        mo += 1
                    else:
                        fn += 1
                else:
                    fp += 1

    # Return the confusion matrix
    return np.array([tp, tn, fp, fn, mo])

def performance_metrics(conf_mat):
    tp, tn, fp, fn, mo = conf_mat
    
    tp_skel = tp + mo
    fp_ori = fp + mo
    
    # Accuracy of oriented network
    if (tp + fp_ori) > 0 and (tp + fn) > 0:
        prec = tp / (tp + fp_ori)
        recall = tp / (tp + fn)
    else:
        prec = recall = 0
    
    if (prec + recall) > 0:
        fscore = 2 * prec * recall / (prec + recall)
    else:
        fscore = 0
    
    # Accuracy of skeleton network
    if (tp_skel + fp) > 0 and (tp_skel + fn) > 0:
        prec_skel = tp_skel / (tp_skel + fp)
        recall_skel = tp_skel / (tp_skel + fn)
    else:
        prec_skel = recall_skel = 0
    
    if (prec_skel + recall_skel) > 0:
        fscore_skel = 2 * prec_skel * recall_skel / (prec_skel + recall_skel)
    else:
        fscore_skel = 0
    
    return np.array([prec, recall, fscore, prec_skel, recall_skel, fscore_skel])

def edge_count(matrix, n_layers):
    bidir_count = inst_count = 0
    num_nodes = matrix.shape[0]
    
    for i in range(num_nodes):
        for j in range(i, num_nodes):
            if matrix[i, j] == 6:
                bidir_count += 1
    
    for i in range(num_nodes // n_layers):
        for j in range(i, num_nodes // n_layers):
            if matrix[i, j] != 0:
                inst_count += 1
    
    return np.array([bidir_count, inst_count])


def parse_args():
    parser = argparse.ArgumentParser()
    # Renamed to match R script
    parser.add_argument("--x", required=True, help="Path to the csv file with variable names")
    parser.add_argument("--modelname", required=True, help="Name of the model")
    parser.add_argument("--vol", required=True, help="Volume of the system")
    parser.add_argument("--exp", type=int, required=True, help="Experiment number")
    parser.add_argument("--seed", help="Seed for noise process", default=None)
    parser.add_argument("--linearised", choices=["TRUE","FALSE"], required=True, help="Using linearised model")
    parser.add_argument("--samprate", required=True, help="Sampling rate for the simulation")
    parser.add_argument("--hidden", nargs="+", default="full", help="List of nodes to omit (default is none)")
    parser.add_argument("--layers", type=int, required=True, help="Number of layers in final network")
    parser.add_argument("--delta_t", type=int, required=True, help="Time interval between layers")
    parser.add_argument("--M_input", type=int, required=True, help="Length of trajectory to input")
    parser.add_argument("--true-adjmat", required=True, help="Path to directory with true adjacency matrices")
    parser.add_argument("--output", required=True, help="Path to output directory")
    parser.add_argument("--verbose", type=int, default=0, help="Print verbose output")
    parser.add_argument("--extrinsic_noise", default=False, help="Extrinsic noise options")

    # Additional arguments to keep method and kernel
    parser.add_argument("--method", choices=["PCMCI+","PC","LPCMCI", "SVARFCI"], default="PCMCI+", help="Method for PCMCI")
    parser.add_argument("--kernel", choices=["ParCorr","GPDC","GPDCtorch","CMIknn"], default="ParCorr", help="Independence test")
    parser.add_argument("--k", type=int, default=1, help="Number of preliminary iterations in LPCMCI algorithm")
    parser.add_argument("--alpha", type=float, default=0.01, help="Significance level for independence test")

    return parser.parse_args()

args = parse_args()

modelname = args.modelname
exp = args.exp
hidden = args.hidden
layers = args.layers
M_input = args.M_input
true_adjmat_path = args.true_adjmat
base_directory = args.output
verbose = args.verbose
extrinsic_noise = args.extrinsic_noise
method = args.method
kernel = args.kernel
k = args.k
alpha = args.alpha
delta_t = args.delta_t

# Read the variable names from x path
with open(args.x, 'r', encoding='utf-8-sig') as f:
    var_names = f.read().splitlines()

if extrinsic_noise:
     var_names.append("L")

if hidden != "full":
    hidden_nodes = []
    for node in hidden:
        for n in node.split(","):
            if n and n!= "full": # ignore empty strings and "full"
                hidden_nodes.append(n)
    if not hidden_nodes:
        hidden_node = "full"
    else:
        for node in hidden_nodes:
            if node not in var_names:
                raise NameError(f"Hidden node {node} not in the model")

        hidden_node = "_".join(hidden_nodes) # name for paths
    
else:
    hidden_node = "full"
    hidden_nodes = []

if not extrinsic_noise:
    true_adjmat = pd.read_csv(f"{true_adjmat_path}/{modelname}_{hidden_node}.csv", header=None).values
else:
    extrinsic_noise_vars = extrinsic_noise.split(",")[:2]
    true_adjmat = pd.read_csv(f"{true_adjmat_path}/{modelname}_extrinsic_{extrinsic_noise_vars[0]}{extrinsic_noise_vars[1]}_{hidden_node}.csv", header=None).values


file_path = f"{base_directory}"
output_path = f"{file_path}/{method}/{kernel}/k{k}/{hidden_node}/{layers}_layers_deltat_{delta_t}/{M_input}"

if not os.path.exists(output_path):
    os.makedirs(output_path, exist_ok=True)
else:
    print(f"Path {output_path} already exists")

trajectory_path = f"{file_path}/trajectory_{exp}.csv"

if not os.path.exists(trajectory_path):
    raise NameError(f"Path {trajectory_path} does not exist")

# Load data
data = pd.read_csv(trajectory_path)
data = data.drop(columns=['timestamp'])

# Detect naming convention and standardize column names
# Check if columns are named 'value1', 'value2', etc. (linearised) or with variable names (nonlinear)
first_col = data.columns[0]
if first_col.startswith('value'):
    # Linearised trajectory: rename columns to variable names
    # Columns are value1, value2, ... corresponding to var_names[0], var_names[1], ...
    rename_map = {}
    for i, col in enumerate(data.columns):
        if col.startswith('value'):
            idx = int(col.replace('value', '')) - 1  # value1 -> index 0
            if idx < len(var_names):
                rename_map[col] = var_names[idx]
    data = data.rename(columns=rename_map)
    if verbose:
        print(f"Renamed linearised trajectory columns: {rename_map}")

# Now columns should be named with variable names
# Remove hidden nodes by their variable names
if hidden_nodes:
    for node in hidden_nodes:
        if node in data.columns:
            data = data.drop(columns=[node])
            if verbose:
                print(f"Dropped hidden node column: {node}")
        else:
            print(f"Warning: Column for hidden node {node} not found in data")
        
        if node in var_names:
            var_names.remove(node)

# Verify that remaining columns match var_names
remaining_data_cols = list(data.columns)
if set(remaining_data_cols) != set(var_names):
    print(f"Warning: Data columns {remaining_data_cols} don't match var_names {var_names}")
    # Reorder data columns to match var_names order if they contain the same elements
    if set(remaining_data_cols) == set(var_names):
        data = data[var_names]
    else:
        # Filter var_names to only include columns that exist in data
        var_names = [v for v in var_names if v in remaining_data_cols]
        data = data[var_names]
        print(f"Adjusted var_names to: {var_names}")

data = data.head(M_input)
data = data.to_numpy()

dataframe = pp.DataFrame(data, 
                        datatime = {0:np.arange(len(data))}, 
                        var_names=var_names)

time_start = datetime.now()

if kernel == "ParCorr":
    from tigramite.independence_tests.parcorr import ParCorr
    tgr_kernel = ParCorr()
elif kernel == "GPDC":
    from tigramite.independence_tests.gpdc import GPDC
    tgr_kernel = GPDC()
elif kernel == "GPDCtorch":
    from tigramite.independence_tests.gpdc_torch import GPDCtorch
    tgr_kernel = GPDCtorch()
elif kernel == "CMIknn":
    from tigramite.independence_tests.cmiknn import CMIknn
    tgr_kernel = CMIknn()

if method == "LPCMCI":
    from tigramite.lpcmci import LPCMCI
    tgr_input = LPCMCI(
        dataframe=dataframe, 
        cond_ind_test=tgr_kernel,
        verbosity=verbose)
elif method == "SVARFCI":
    # svarfci.py (from https://github.com/jakobrunge/neurips2020) lives alongside this script
    from svarfci import SVARFCI
    tgr_input = SVARFCI(
        dataframe=dataframe, 
        cond_ind_test=tgr_kernel)
else:
    from tigramite.pcmci import PCMCI
    tgr_input = PCMCI(
        dataframe=dataframe, 
        cond_ind_test=tgr_kernel,
        verbosity=verbose)

if method == "PCMCI+":
    results = tgr_input.run_pcmciplus(tau_max=layers-1, pc_alpha=alpha)
elif method == "PC":
    results = tgr_input.run_pcalg(tau_max=layers-1, pc_alpha=alpha)
elif method == "LPCMCI":
    results = tgr_input.run_lpcmci(tau_max=layers-1, pc_alpha=alpha, n_preliminary_iterations=k)
elif method == "SVARFCI":
    results = tgr_input.run_svarfci(tau_max=layers-1, pc_alpha=alpha, fix_all_edges_before_final_orientation=True, verbosity=verbose)

#val_matrix = results['val_matrix']
#link_matrix = results['graph']

if method != "SVARFCI":
    val_matrix = results['val_matrix']
    link_matrix = results['graph']
else:
    val_matrix = tgr_input.val_min_matrix
    link_matrix = tgr_input.graph

time_exec = (datetime.now() - time_start).total_seconds()

df_links = convert_link_matrix_into_df(method, val_matrix, link_matrix, var_names, layers-1, flatten=False)
df_links.to_csv(f"{output_path}/edge_summary_{exp}.csv", index=False)

adj_matrix = link_matrix_to_adjacency_matrix(link_matrix)
np.savetxt(f"{output_path}/adjmat_{exp}.csv", adj_matrix, delimiter=" ", fmt='%d', comments='', header='')

conf_mat = calculate_confusion_matrix(adj_matrix, true_adjmat, layers)
edge_counts = edge_count(adj_matrix, layers)

# Create an empty DataFrame for storing the evaluation results
evaluation_result_df = pd.DataFrame(columns=[
    "TP", "TN", "FP", "FN", "MO", "prec", "recall", "fscore",
    "skel_prec", "skel_recall", "skel_fscore", "bidirected_count", "instantaneous_count", "execution_time"
])

# Calculate performance metrics
performance = performance_metrics(conf_mat)

# Combine results into a single array
results = np.concatenate((conf_mat, performance, edge_counts, [time_exec]))

# Append the results to the DataFrame
evaluation_result_df.loc[0] = results
evaluation_result_df.to_csv(f"{output_path}/evaluation_result.csv", index=False)
