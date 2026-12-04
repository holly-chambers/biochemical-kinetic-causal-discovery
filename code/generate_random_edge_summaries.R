#!/usr/bin/env Rscript
# generate_random_edge_summaries.R
#
# Generates random edge summary files matching the sparsity of predicted networks
# for use as a negative control (e.g. in hidden_node_indicator_summary.py).
#
# For each predicted network (tMIIC, PCMCI+, LPCMCI, or SVARFCI), this script:
# 1. Reads the existing adjacency matrix
# 2. Computes separate sparsity for contemporaneous and lagged blocks
# 3. Generates N random adjacency matrices with matching sparsity
# 4. Outputs edge_summary_{exp}_rand{k}.csv files

#install.packages(c("pcalg"), type = "source", repos = "https://cloud.r-project.org")

library(argparser)
library(dplyr)
library(readr)
library(pcalg)

# Load tmiic_utilities.R from the same directory as this script
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- if (length(script_arg) > 0) dirname(normalizePath(sub("^--file=", "", script_arg))) else getwd()
source(file.path(script_dir, "tmiic_utilities.R"))

# Parse command-line arguments
p <- arg_parser("Generate random edge summaries matching predicted network sparsity")
p <- add_argument(p, "--x", help = "Path to the csv file with the variable names", type = "character")
p <- add_argument(p, "--true_adjmat", help = "Path to directory with true adjacency matrices", type = "character")
p <- add_argument(p, "--exp_config", help = "Path to experiment config CSV (exp,samprate,layers)", type = "character")
p <- add_argument(p, "--base_dir", help = "Base directory for data", type = "character")
p <- add_argument(p, "--model", help = "Model name (e.g., mmrev)", type = "character")
p <- add_argument(p, "--lin", help = "Linearisation type (e.g., nonlinear_zeroboundary_extrinsic)", type = "character")
p <- add_argument(p, "--vol", help = "Volume (e.g., vol_10000)", type = "character")
p <- add_argument(p, "--seed", help = "Seed of the simulated trajectory (selects the seed_<seed> directory)", type = "integer", default = 1)
p <- add_argument(p, "--random_seed", help = "Seed for the random number generator used to generate the random networks", type = "integer", default = 1)
p <- add_argument(p, "--extrinsic_noise", help = "Comma-separated string for extrinsic noise parameters. Defaults to FALSE if omitted", type = "character", default = "#NO_EXT_SPECIFIED#")
p <- add_argument(p, "--methods", help = "Comma-separated methods (e.g., tMIIC,LPCMCI/GPDCtorch/k4)", type = "character")
p <- add_argument(p, "--hidden", help = "Hidden node string (e.g., L_X3)", type = "character")
p <- add_argument(p, "--traj_lens", help = "Comma-separated trajectory lengths", type = "character")
p <- add_argument(p, "--n_random", help = "Number of random networks to generate per prediction", type = "integer", default = 10)
p <- add_argument(p, "--exps", help = "Comma-separated list of experiments to process (optional, processes all if not provided)", type = "character", default = NA)
p <- add_argument(p, "--save_adjmats", help = "Whether to save the generated random adjacency matrices as CSV files", type = "logical", default = FALSE)
p <- add_argument(p, "--save_edgesummaries", help = "Whether to save the generated random edge summaries as CSV files", type = "logical", default = FALSE)
p <- add_argument(p, "--save_metrics", help = "Whether to save the performance metrics as CSV files", type = "logical", default = TRUE)
p <- add_argument(p, "--verbose", help = "Print verbose output", type = "logical", default = FALSE)
p <- add_argument(p, "--time_collapse_sparsity", help = "How sparsity is matched when generating random networks. option1: a single overall, time-collapsed sparsity; option2 (default): separate contemporaneous and markovian (lag 1) sparsity, with delayed (lag >= 2) edges time-collapsed and placed in the lag 2 block; option3: separate contemporaneous, markovian and delayed sparsity, with delayed edges spread over all lags >= 2", type = "character", default = "option2")
p <- add_argument(p, "--output_dir", help = "Directory to save random edge summaries and metrics (defaults to base_dir/random_edge_summaries)", type = "character", default = NA)
argv <- parse_args(p)

# Parse arguments
x_path <- argv$x
true_adjmat_path <- argv$true_adjmat
if (!file.exists(true_adjmat_path)) {
  stop("The true adjacency matrix directory: ", true_adjmat_path, " does not exist")
}
exp_config_path <- argv$exp_config
base_dir <- argv$base_dir
model <- argv$model
lin <- argv$lin
vol <- argv$vol
seed <- argv$seed
random_seed <- argv$random_seed
if (argv$extrinsic_noise == "#NO_EXT_SPECIFIED#") {
  extrinsic_noise <- FALSE
} else {
  extrinsic_noise <- argv$extrinsic_noise
}
methods <- strsplit(argv$methods, ",")[[1]]
hidden <- argv$hidden
traj_lens <- as.numeric(strsplit(argv$traj_lens, ",")[[1]])
n_random <- argv$n_random
exps_filter <- argv$exps
save_adjmats <- argv$save_adjmats
save_edgesummaries <- argv$save_edgesummaries
save_metrics <- argv$save_metrics
verbose <- argv$verbose
output_dir <- argv$output_dir
# Read variable names
x <- read_csv(x_path, col_names = FALSE, show_col_types = FALSE)
var_names <- x[[1]]

# Read experiment config
exp_config <- read_csv(exp_config_path, show_col_types = FALSE)

# Filter experiments if --exps is provided
if (!is.na(exps_filter)) {
  exps_to_process <- as.integer(strsplit(exps_filter, ",")[[1]])
  exp_config <- exp_config %>% filter(exp %in% exps_to_process)
  cat(sprintf("Filtered to %d experiments: %s\n", nrow(exp_config), exps_filter))
}

# Read in ground truth adjacency matrix
if (!is.logical(extrinsic_noise)) {
  extrinsic_noise_vars <- unlist(strsplit(extrinsic_noise, ","))[1:2]
  extrinsic_noise_param <- unlist(strsplit(extrinsic_noise, ","))[4]
  #true_adjmat_path <- file.path(true_adjmat_path, paste0(model, "_extrinsic_", extrinsic_noise_vars[1], extrinsic_noise_vars[2], "_", hidden, ".csv"))
}

# Read ground truth adjacency matrix
if (!file.exists(true_adjmat_path)) {
  stop(sprintf("True adjacency matrix not found: %s", true_adjmat_path))
}
true_adjmat <- as.matrix(read_csv(true_adjmat_path, col_names = FALSE, show_col_types = FALSE))

sparsity_option <- argv$time_collapse_sparsity
if (sparsity_option == "option1") {
  cat("Using overall sparsity for random network generation\n")
} else if (sparsity_option == "option2") {
  cat("Using separate contemporaneous/markovian sparsity and time-collapsed delayed sparsity for random network generation (default)\n")
} else if (sparsity_option == "option3") {
  cat("Using separate contemporaneous/markovian/delayed sparsity for random network generation\n")
} else {
  stop("--time_collapse_sparsity must be one of option1, option2, option3; got: ", sparsity_option)
}

# Seed the random number generator so that the random networks are reproducible
set.seed(random_seed)
cat(sprintf("Random seed: %d\n", random_seed))

# Main processing loop
cat("Starting random edge summary generation...\n")
cat(sprintf("Processing %d experiments with %d methods and %d trajectory lengths\n", 
            nrow(exp_config), length(methods), length(traj_lens)))

for (row_idx in seq_len(nrow(exp_config))) {
  exp <- exp_config$exp[row_idx]
  samprate <- exp_config$samprate[row_idx]
  layers <- as.integer(exp_config$layers[row_idx])
  
  # Convert samprate to string format
  if (samprate == 0.1) {
    samprate_str <- "samp_1e-01"
  } else if (samprate == 1.0) {
    samprate_str <- "samp_1e+00"
  } else if (samprate == 0.001) {
    samprate_str <- "samp_1e-03"
  } else if (samprate == 0.01) {
    samprate_str <- "samp_1e-02"
  } else {
    samprate_str <- sprintf("samp_%s", samprate)
  }
  
  for (method in methods) {
    for (tl in traj_lens) {
      # Convert tl to integer string to avoid scientific notation (e.g., 1e+05)
      tl_str <- sprintf("%.0f", tl)
      
      # Construct path to adjacency matrix
      exp_path <- file.path(base_dir, model, lin, vol, samprate_str, 
                            paste0("exp_", exp), paste0("seed_", seed))
      
      if (!is.logical(extrinsic_noise)) {
        exp_path <- file.path(exp_path, paste0("ext_param_", extrinsic_noise_param))
      }
      
      adjmat_dir <- file.path(exp_path, method, hidden, 
                              paste0(layers, "_layers_deltat_1"), tl_str)
      adjmat_path <- file.path(adjmat_dir, paste0("adjmat_", exp, ".csv"))
      
      if (!file.exists(adjmat_path)) {
        if (verbose) {
          cat(sprintf("Skipping: adjmat not found at %s\n", adjmat_path))
        }
        next
      }
      
      # Read adjacency matrix
      adjmat <- as.matrix(read.table(adjmat_path, header = FALSE, sep = " "))
      n_nodes <- nrow(adjmat) / layers
      
      # Compute sparsity
      sparsity <- compute_sparsity(adjmat, n_nodes, layers, sparsity_option)
      
      if (verbose) {
        cat(sprintf("Exp %d, method %s, tl %s: contemp_sparsity=%.3f, markovian_sparsity=%.3f, delayed_sparsity=%.3f\n",
                    exp, method, tl_str, sparsity$contemp_sparsity, sparsity$markovian_sparsity, sparsity$delayed_sparsity))
      }
      
      # Collect metrics for all random networks
      all_metrics <- list()
      

      output_path <- file.path(output_dir, model, lin, vol, samprate_str, 
                        paste0("exp_", exp), paste0("seed_", seed))
  
      if (!is.logical(extrinsic_noise)) {
        output_path <- file.path(output_path, paste0("ext_param_", extrinsic_noise_param))
      }
      
      output_path <- file.path(output_path, method, hidden, 
                              paste0(layers, "_layers_deltat_1"), tl_str)
      
      dir.create(output_path, recursive = TRUE, showWarnings = FALSE)
      
      # Generate random networks
      for (k in seq_len(n_random)) {
        tryCatch({
          random_mat <- generate_random_matrix(var_names, layers, 
                                              sparsity$contemp_sparsity, 
                                              sparsity$markovian_sparsity,
                                              sparsity$delayed_sparsity,
                                              sparsity_option,
                                              sparsity$bidir_proportion)
          # Compute performance metrics of the random network against the ground truth
          if (sparsity_option == "option1") {
            conf_mat <- calculate_confusion_matrix_collapsed(random_mat, true_adjmat, length(var_names), layers)
          } else {
            conf_mat <- calculate_confusion_matrix(random_mat, true_adjmat, layers, sparsity_option)
          }
          perf_metrics <- performance_metrics(conf_mat)
          
          # Combine all metrics into a single row with random network index
          metrics_row <- cbind(
            data.frame(rand_idx = k),
            conf_mat,
            perf_metrics
            #edge_counts
          )

          all_metrics[[k]] <- metrics_row
          
          # Save edge summary (optional)
          if (save_edgesummaries) {
            # Convert to edge summary
            edge_summary <- adjmat_to_edge_summary(random_mat, var_names, layers)
            output_file <- file.path(output_path, sprintf("edge_summary_%d_rand%d.csv", exp, k))
            write_csv(edge_summary, output_file)
          }

          # Save adjacency matrix (optional)
          if (save_adjmats) {
            output_adjmat_path <- file.path(output_path, sprintf("adjmat_%d_rand%d.csv", exp, k))
            write.table(random_mat, output_adjmat_path, row.names = FALSE, col.names = FALSE, sep = " ")
          }
        }, error = function(e) {
          cat(sprintf("Error in random iteration %d for exp %d: %s\n", k, exp, e$message))
        })
      }
      
      # Combine all metrics into a single dataframe and save
      if (save_metrics && length(all_metrics) > 0) {
        combined_metrics <- bind_rows(all_metrics)
        metrics_output_path <- file.path(output_path, sprintf("random_baseline_metrics_%d.csv", exp))
        write_csv(combined_metrics, metrics_output_path)
        cat(sprintf("Saved random baseline metrics to %s\n", metrics_output_path))
        
        if (verbose) {
          cat(sprintf("  Saved metrics: %s (%d random networks)\n", metrics_output_path, n_random))
        }
      }
    }
  }
}

cat("Random edge generation complete.\n")
