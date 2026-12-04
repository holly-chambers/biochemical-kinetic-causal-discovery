import numpy as np
import pandas as pd
import os
import sys
import argparse

"""
Processes and aggregates data from multiple experiments with different configurations based on the 
command-line arguments provided, saving the results to a CSV file.
"""

def reorder_xy(x, y):
    if x > y:
        return y, x
    return x, y

# Parse the command-line arguments
def parse_args():
    parser = argparse.ArgumentParser(description='Process and aggregate data from multiple experiments with different configurations')
    parser.add_argument('--output', type=str, nargs='+', help='Path to the output directory')
    parser.add_argument('--x', type=str, help='Path to the csv file with the variable names')
    parser.add_argument('--modelnames', type=str, nargs='+', help='Models for the evaluation')
    parser.add_argument('--linearisations', type=str, nargs='+', help='Linearisations for the evaluation')
    parser.add_argument('--volumes', type=str, nargs='+', help='Volumes for the evaluation')
    parser.add_argument('--samprates', type=str, nargs='+', help='Sampling rates for the evaluation')
    parser.add_argument('--exps', nargs='+', help='Experiments for the evaluation')
    parser.add_argument('--seeds', nargs='+', help='Random seeds for the evaluation')
    parser.add_argument('--methods', type=str, nargs='+', help='Methods for the evaluation. Note if PCMCI methods are used, the kernel and value of k should also be supplied as, e.g. PCMCI+/ParCorr/k1')
    parser.add_argument('--hidden', nargs='+', help='Hidden nodes for the evaluation', default=['full'])
    parser.add_argument('--layers', type=str, nargs='+', help='Number of layers for the evaluation')
    parser.add_argument('--M', nargs='+', help='Trajectory lengths for the evaluation')
    parser.add_argument('--extrinsic_noise_params', nargs='+', default=False, help='Extrinsic noise parameters as list of strings (optional)')
    parser.add_argument('--exp_config', type=str, help='Path to CSV config file for experiments (exp,samprate,layers)', default=None)
    parser.add_argument('--params', action='store_true', help='Include parameters in the evaluation?', default=False)
    parser.add_argument('--ss', action='store_true', help='Include steady states in the evaluation?', default=False)
    parser.add_argument('--covs', action='store_true', help='Include covariance matrices in the evaluation?', default=False)
    parser.add_argument('--K', action='store_true', help='Include K matrices in the evaluation?', default=False)
    parser.add_argument('--edgesum', action='store_true', help='Include edge summary in the evaluation?', default=False)
    parser.add_argument('--savename', type=str, help='Name for the output table')
    parser.add_argument('--random_baseline', action='store_true', help='Process random baseline edge summaries instead of real predictions', default=False)
    args = parser.parse_args()
    return args

args = parse_args()
results = []

#print("Starting to process the results...")

# Load 'x' from the CSV file if '--covs' is True
if args.covs or args.K:
    x = pd.read_csv(args.x, header=None).iloc[:, 0].tolist()

# Handle 'exps' argument
exps = []
if args.exps:
    if len(args.exps) == 1 and args.exps[0].isdigit():
        exps = range(int(args.exps[0]) + 1)
    else:
        exps = [int(exp) for exp in args.exps]

# Handle 'seeds' argument
if len(args.seeds) == 1 and args.seeds[0].isdigit():
    seeds = range(1, int(args.seeds[0]) + 1)
else:
    seeds = [int(seed) for seed in args.seeds if int(seed) != 0]

# Prepare configurations list
configurations = []
if args.exp_config:
    # Read config file and build list of dictionaries
    if os.path.exists(args.exp_config):
        df_config = pd.read_csv(args.exp_config)
        for _, row in df_config.iterrows():
            exp = int(row['exp'])
            
            # Format samprate string (same mapping as generate_random_edge_summaries.R)
            sr = row['samprate']
            if float(sr) == 0.1:
                d = "samp_1e-01"
            elif float(sr) == 1.0:
                d = "samp_1e+00"
            elif float(sr) == 0.001:
                d = "samp_1e-03"
            elif float(sr) == 0.01:
                d = "samp_1e-02"
            else:
                d = f"samp_{sr}"
            
            # Format layers string
            # Input might be 7.0 or 7, matching bash logic which takes int part
            lay_num = int(float(row['layers']))
            lay = f"{lay_num}_layers_deltat_1"
            
            configurations.append({'exp': exp, 'd': d, 'lay': lay})
    else:
        print(f"Config file {args.exp_config} not found.")
        sys.exit(1)
elif args.samprates and args.exps and args.layers:
    # Use Cartesian product of arguments if no config file
    for d in args.samprates:
        if d == "0.001":
            d = "samp_1e-03"
        elif d == "0.01":
            d = "samp_1e-02"
        elif d == "0.1":
            d = "samp_1e-01"
        elif d == "1.0":
            d = "samp_1e+00"
        for exp in exps:
            for lay in args.layers:
                configurations.append({'exp': exp, 'd': d, 'lay': lay})
else:
    print("Either --exp_config or (--samprates, --exps, --layers) must be provided.")
    sys.exit(1)

for model in args.modelnames:
    for lin in args.linearisations:
        for vol in args.volumes:
            for config in configurations:
                d = config['d']
                exp = config['exp']
                lay = config['lay']
                
                for seed in seeds:
                    extrinsic_params = args.extrinsic_noise_params if args.extrinsic_noise_params else [None]
                    for extrinsic_param in extrinsic_params:
                        for method in args.methods:
                            for hidden in args.hidden:
                                # Removed 'lay' loop here as it's now in 'config'
                                for tl in args.M:
                                    for out_dir in args.output:
                                        # Construct the base path components
                                        base_path = f"{out_dir}/{model}/{lin}/{vol}/{d}/exp_{exp}"
                                        
                                        # written by generate_trajectories.jl to the exp_<exp> directory
                                        param_path = f"{base_path}/parameters.csv"
                                        ss_path = f"{base_path}/steady_state.csv"
                                        covs_path = f"{base_path}/cov_mat_{exp}.csv"
                                        K_path = f"{base_path}/K_mat_{exp}.csv"

                                        eval_path = f"{base_path}/seed_{seed}"
                                        if extrinsic_param:
                                            eval_path += f"/ext_param_{extrinsic_param}"

                                        file_path = f"{eval_path}/{method}/{hidden}/{lay}/{tl}/evaluation_result.csv"
                                        edge_sum_file_path = f"{eval_path}/{method}/{hidden}/{lay}/{tl}/edge_summary_{exp}.csv"

                                        if hidden != 'full':
                                            print(file_path)

                                        # Initialize dictionaries
                                        params_dict = {}
                                        ss_dict = {}
                                        covs_dict = {}
                                        K_dict = {}

                                        # Read parameter files if they exist and flags are set
                                        if os.path.exists(param_path) and args.params:
                                            #print(f"Processing {param_path}")
                                            params = pd.read_csv(param_path)
                                            #print(f"params shape: {params.shape}")
                                            params_dict = params.iloc[0].to_dict()
                                            #print(f"params dictionary: {params_dict}")

                                        if os.path.exists(ss_path) and args.ss:
                                            #print(f"Processing {ss_path}")
                                            ss = pd.read_csv(ss_path)
                                            #print(f"ss shape: {ss.shape}")
                                            ss_dict = ss.iloc[0].to_dict()
                                            #print(f"ss dictionary: {ss_dict}")

                                        if os.path.exists(covs_path) and args.covs:
                                            covs = pd.read_csv(covs_path)
                                            for i in range(len(x)):
                                                for j in range(len(x)):
                                                    covs_dict[(x[i], x[j])] = covs.iloc[i, j]

                                        if os.path.exists(K_path) and args.K:
                                            #print(f"Processing {K_path}")
                                            K = pd.read_csv(K_path)
                                            #print(f"K shape: {K.shape}")
                                            num_rows, num_cols = K.shape
                                            for i in range(num_rows):
                                                for j in range(num_cols):
                                                    K_dict[f'K_{i+1}{j+1}'] = K.iloc[i, j]
                                            #print(f"K dictionary: {K_dict}")

                                        if os.path.exists(file_path):
                                            #print(f"Reading data from {file_path}")
                                            data = pd.read_csv(file_path)
                                            #print(f"data shape: {data.shape}")
                                            data['model'] = model
                                            data['lin'] = lin
                                            data['vol'] = vol
                                            data['d'] = d
                                            data['exp'] = exp
                                            data['seed'] = seed
                                            data['extrinsic_param'] = extrinsic_param if extrinsic_param else "None"
                                            data['method'] = method
                                            data['hidden'] = hidden
                                            data['lay'] = lay
                                            data['tl'] = tl

                                            # Append parameters and other data
                                            for key, value in params_dict.items():
                                                if key != 'vol':
                                                    data[key] = value
                                            for key, value in ss_dict.items():
                                                data[key] = value
                                            for key, value in covs_dict.items():
                                                data[f'{key[0]}-{key[1]}_cov'] = value
                                            for key, value in K_dict.items():
                                                data[key] = value

                                            #print(f"So far data looks like: {data}")

                                            if not args.random_baseline and args.edgesum and os.path.exists(edge_sum_file_path):
                                                #print(f"Reading edge summary from {edge_sum_file_path}")
                                                edge_summary = pd.read_csv(edge_sum_file_path)
                                                #print(f"edge_summary shape: {edge_summary.shape}")
                                                
                                                # Collect new columns in a dictionary first to avoid fragmentation
                                                new_cols = {}

                                                if method == 'tMIIC':
                                                    for _, row in edge_summary.iterrows():
                                                            x, y = reorder_xy(row['x'], row['y'])
                                                            info_shifted = row['info_shifted']
                                                            if 'ort_inferred' in row:
                                                                ort_inferred = row['ort_inferred']
                                                            elif 'infOrt' in row:
                                                                ort_inferred = row['infOrt']
                                                            else:
                                                                ort_inferred = None
                                                            col_name_info_shifted = f'{x}-{y}_info_shifted'
                                                            col_name_ort_inferred = f'{x}-{y}_ort_inferred'
                                                            new_cols[col_name_info_shifted] = info_shifted
                                                            new_cols[col_name_ort_inferred] = ort_inferred
                                                else:
                                                    #if sys.argv[1]  in ['PCMCI+', 'LPCMCI'] or lay == 'LPCMCI/ParCorr/X3_3_layers':
                                                    for _, row in edge_summary.iterrows():
                                                        x, y = reorder_xy(row['x'], row['y'])
                                                        partial_correlation = row['partial_correlation']
                                                        if 'ort_inferred' in row:
                                                            ort_inferred = row['ort_inferred']
                                                        elif 'infOrt' in row:
                                                            ort_inferred = row['infOrt']
                                                        else:
                                                            ort_inferred = None
                                                        col_name_partial_correlation = f'{x}-{y}_partial_correlation'
                                                        col_name_ort_inferred = f'{x}-{y}_ort_inferred'
                                                        new_cols[col_name_partial_correlation] = partial_correlation
                                                        new_cols[col_name_ort_inferred] = ort_inferred
                                                
                                                if new_cols:
                                                    # Convert new columns to a DataFrame and reset index to match 'data' which usually has 1 row
                                                    new_cols_df = pd.DataFrame([new_cols])
                                                    # If 'data' has more than one row, we might need to tile new_cols_df, but here data seems to be single row agg
                                                    # Assuming 'data' is the base row we are augmenting.
                                                    
                                                    # Concatenate the new columns
                                                    data = pd.concat([data.reset_index(drop=True), new_cols_df], axis=1)

                                            if not args.random_baseline:
                                                results.append(data)
                                            
                                            # Process random baseline metrics if requested
                                            if args.random_baseline:
                                                base_dir = f"{eval_path}/{method}/{hidden}/{lay}/{tl}"
                                                rand_metrics_path = f"{base_dir}/random_baseline_metrics_{exp}.csv"
                                                #print(rand_metrics_path)
                                                if os.path.exists(rand_metrics_path):
                                                    #print(f"Reading random baseline metrics from {rand_metrics_path}")
                                                    rand_metrics_df = pd.read_csv(rand_metrics_path)
                                                    
                                                    # Add identifying columns to the metrics dataframe
                                                    rand_metrics_df['model'] = model
                                                    rand_metrics_df['lin'] = lin
                                                    rand_metrics_df['vol'] = vol
                                                    rand_metrics_df['d'] = d
                                                    rand_metrics_df['exp'] = exp
                                                    rand_metrics_df['seed'] = seed
                                                    rand_metrics_df['extrinsic_param'] = extrinsic_param if extrinsic_param else "None"
                                                    rand_metrics_df['method'] = f"Random_{method}"
                                                    rand_metrics_df['hidden'] = hidden
                                                    rand_metrics_df['lay'] = lay
                                                    rand_metrics_df['tl'] = tl
                                                    
                                                    # Add simulation parameters if available (from params_dict)
                                                    for key, value in params_dict.items():
                                                        if key != 'vol':
                                                            rand_metrics_df[key] = value
                                                    
                                                    results.append(rand_metrics_df)

                                            #print(f"Processed {file_path}: data looks like {data}, \nresults looks like {results}")
                                        else:
                                            print(f"File {file_path} does not exist.")
                                            continue

# Save the results to the output directory
try:
    if results:
        results_df = pd.concat(results, ignore_index=True)
        results_df.to_csv(f"{args.output[0]}/{args.savename}_evaluation_results.csv", index=False)
    else:
        print("Warning: No valid results found to process.")
except Exception as e:
    print(f"Error concatenating the results: {e}")
