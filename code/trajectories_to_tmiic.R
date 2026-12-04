library(argparser)
library(tidyverse)
library(miic)

# Load tmiic_utilities.R from the same directory as this script
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_dir <- if (length(script_arg) > 0) dirname(normalizePath(sub("^--file=", "", script_arg))) else getwd()
source(file.path(script_dir, "tmiic_utilities.R"))

p <- arg_parser("Trajectories to tMIIC")
p <- add_argument(p, "--x", help = "Path to the csv file with the variable names", type = "character")
p <- add_argument(p, "--modelname", help = "Name of the model", type = "character")
p <- add_argument(p, "--vol", help = "Volume of the system", type = "character")
p <- add_argument(p, "--exp", help = "Experiment number of parameter set", type = "character")
p <- add_argument(p, "--seed", help = "Seed from the noise process", type = "character")
p <- add_argument(p, "--linearised", help = "Using linearised model", type = "character")
p <- add_argument(p, "--samprate", help = "Sampling rate for the simulation", type = "character")
p <- add_argument(p, "--hidden", help = "List of nodes to omit (default is none)", nargs = "+", default = NA)
p <- add_argument(p, "--layers", help = "Number of layers in the final network (n_layers argument to MIIC)", type = "integer")
p <- add_argument(p, "--delta_t", help = "Time interval between layers (delta_t argument to MIIC)", type = "numeric")
p <- add_argument(p, "--M_input", help = "Length of the trajectory to input to MIIC", type = "integer", default = NA)
p <- add_argument(p, "--n_threads", help = "Number of threads for tMIIC (n_threads argument to MIIC)", type = "integer", default = 24)
p <- add_argument(p, "--true-adjmat", help = "Path to directory with true adjacency matrices", type = "character")
p <- add_argument(p, "--output", help = "Path to the output directory", type = "character")
p <- add_argument(p, "--verbose", help = "Print verbose output", type = "logical", default = FALSE)
p <- add_argument(p, "--extrinsic_noise", help = "Comma-separated string for extrinsic noise parameters. Defaults to FALSE if omitted", type = "character", default = "#NO_EXT_SPECIFIED#")

argv <- parse_args(p)

x_path <- argv$x
if (!file.exists(x_path)) {
  stop("The variable name file: ", x_path, "does not exist")
}
modelname <- argv$modelname
vol <- argv$vol
exp <- argv$exp
rand_seed <- argv$seed
lin_arg <- argv$linearised
lin <- ifelse(lin_arg == "TRUE", "linear", "nonlinear")
samprate <- argv$samprate
hidden_arg <- argv$hidden
hidden <- if (anyNA(hidden_arg)) NA else strsplit(hidden_arg, ",")[[1]]
hidden_str <- if (!anyNA(hidden)) paste(hidden, collapse = "_") else "full"
print(paste("hidden_str:", hidden_str))
layers <- argv$layers
delta_t <- argv$delta_t
traj_len <- argv$M_input
n_threads <- argv$n_threads
true_adjmat_path <- argv$true_adjmat
if (!dir.exists(true_adjmat_path)) {
  stop("The true adjacency matrix directory: ", true_adjmat_path, "does not exist")
}
output_dir <- argv$output
verbose <- argv$verbose
if (argv$extrinsic_noise == "#NO_EXT_SPECIFIED#") {
  extrinsic_noise <- FALSE
} else {
  extrinsic_noise <- argv$extrinsic_noise
}

# Read in the trajectory column names
x <- read_csv(x_path, col_names = F, show_col_types = F)
traj_colnames <- c("Time", x[[1]])

if (is.logical(extrinsic_noise)) {
   if (extrinsic_noise == FALSE) {
    true_adjmat <- read_csv(file.path(true_adjmat_path, paste0(modelname, "_", hidden_str, ".csv")), col_names = F, show_col_types = F)
   }
} else{
  extrinsic_noise_vars <- unlist(strsplit(extrinsic_noise, ","))[1:2]
  true_adjmat <- read_csv(file.path(true_adjmat_path, paste0(modelname, "_extrinsic_", extrinsic_noise_vars[1], extrinsic_noise_vars[2], "_", hidden_str, ".csv")), col_names = F, show_col_types = F)
  traj_colnames <- c(traj_colnames, "L")
}

base_directory <- output_dir
file_path <- file.path(base_directory, paste0("trajectory_", exp, ".csv"))

if (verbose) {
  print(paste0("Beginning tMIIC for ", file_path, "with ", layers, " layers, delta_t = ", delta_t, " and ", traj_len, " samples"))
}

if (file.exists(file_path)) {
  
  traj <- read_csv(file_path, show_col_types = FALSE)

  # if traj_len is NA then use the full trajectory
  if (anyNA(traj_len)){
    traj_len <- dim(traj)[1]
  }

  if (dim(traj)[1] < traj_len){
    stop(paste0("trajectory length is less than M_input: ", traj_len))
  }

  tmiic_directory <- file.path(base_directory, "tMIIC", hidden_str, paste0(layers, "_layers_deltat_", delta_t), traj_len)

  if (!dir.exists(tmiic_directory)) {
    dir.create(tmiic_directory, recursive = TRUE, showWarnings = FALSE)
  }

  if (file.exists(paste0(tmiic_directory, "/adjmat_", exp, ".csv"))) {
    stop(paste0("tMIIC already run for ", file_path))
  }
  
  if (dim(traj)[1] >= traj_len){
    traj_time <- cbind(seq(traj_len), traj[1:traj_len, -1])
    colnames(traj_time) <- traj_colnames
      
    if (!anyNA(hidden)) {
      traj_time <- traj_time[ , !colnames(traj_time) %in% hidden]
    }
    print(paste0("traj_time colnames: ", paste(colnames(traj_time), collapse = ", ")))
    # Running tMIIC and saving the adjacency matrix and edge summary
    run_tmiic(traj_time, true_adjmat, layers, delta_t, hidden, traj_colnames, tmiic_directory, exp, n_threads)

    if (verbose) {
      print(paste0("tMIIC complete for ", file_path))
    }

  } else{
    stop(paste0("error with trajectory for ", file_path))
  }

} else{
  stop(paste0("no trajectory found in ", file_path))
}