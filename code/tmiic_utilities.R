# Contains utility functions for tMIIC, including adjacency matrix conversion, sparsity computation, random matrix generation, edge summary creation, and confusion matrix calculation.

# ------------------------------------------------------------------------------
# tMIIC helpers
# ------------------------------------------------------------------------------
edge_count <- function(matrix, n_layers){
  bidir_count <- 0
  inst_count <- 0
  num_nodes <- nrow(matrix)
  
  for (i in 1:num_nodes) {
    for (j in i:num_nodes){
      if (matrix[i, j] == 6) {
        bidir_count <- bidir_count + 1
      }
    }
  }

  for (i in 1:(num_nodes %/% n_layers)) {
    for (j in i:(num_nodes %/% n_layers)){
      if (matrix[i, j] != 0) {
        inst_count <- inst_count + 1
      }
    }
  }   
    
  edge_count_df <- data.frame(
    bidir_count = bidir_count,
    inst_count = inst_count
  )
  return(edge_count_df)
}

run_tmiic <- function(traj_time, true_adjmat, n_lay, delta_t, hidden, traj_colnames, output_directory, i, n_threads = 24) {
  tryCatch({
    start_time <- Sys.time()

    # Run tMIIC
    miic_output <- miic(
      input_data = traj_time, 
      mode = 'TS', 
      n_layers = n_lay, 
      delta_t = delta_t, 
      latent = ifelse(anyNA(hidden), "no", "yes"), 
      n_threads = n_threads
    )
    end_time <- Sys.time()

    adjmat <- as.data.frame(miic_output$adj_matrix)
    edge_summary <- as.data.frame(miic_output$summary)
    orient_prob <- as.data.frame(miic_output$triples)

    adjmat_mat <- as.matrix(adjmat)
    true_adjmat_mat <- as.matrix(true_adjmat)

    # The inferred network is evaluated without time-collapsing the ground truth ("option3");
    # the "option2" collapse in calculate_confusion_matrix only applies to option2 random networks
    # (generated separately by generate_random_edge_summaries.R)
    conf_mat <- calculate_confusion_matrix(adjmat_mat, true_adjmat_mat, n_lay, "option3")
    edge_count_result <- edge_count(adjmat, n_lay)
    ex_time <- signif(difftime(end_time, start_time, units = "secs"), digits = 4)

    # Initialize the data frame with NA values
    evaluation_result_df <- data.frame(
        TP = integer(1), TN = integer(1), FP = integer(1), FN = integer(1), MO = integer(1),
        prec = double(1), recall = double(1), fscore = double(1),
        skel_prec = double(1), skel_recall = double(1), skel_fscore = double(1),
        bidirected_count = integer(1), instantaneous_count = integer(1), execution_time = double(1)
    )

    # Assign values to the data frame
    evaluation_result_df$TP <- conf_mat$TP
    evaluation_result_df$TN <- conf_mat$TN
    evaluation_result_df$FP <- conf_mat$FP
    evaluation_result_df$FN <- conf_mat$FN
    evaluation_result_df$MO <- conf_mat$MO

    perf_metrics <- performance_metrics(conf_mat)
    evaluation_result_df$prec <- perf_metrics$prec
    evaluation_result_df$recall <- perf_metrics$recall
    evaluation_result_df$fscore <- perf_metrics$fscore
    evaluation_result_df$skel_prec <- perf_metrics$prec_skel
    evaluation_result_df$skel_recall <- perf_metrics$recall_skel
    evaluation_result_df$skel_fscore <- perf_metrics$fscore_skel

    evaluation_result_df$bidirected_count <- edge_count_result$bidir_count
    evaluation_result_df$instantaneous_count <- edge_count_result$inst_count
    evaluation_result_df$execution_time <- as.numeric(ex_time)

    write.table(adjmat, paste0(output_directory, "/adjmat_", i, ".csv"), row.names = F, col.names = F)
    write_csv(edge_summary, paste0(output_directory, "/edge_summary_", i, ".csv"))
    write_csv(orient_prob, paste0(output_directory, "/orientations_prob_", i, ".csv"))
    write_csv(evaluation_result_df, paste0(output_directory, "/evaluation_result.csv"))
    
    # Calculate node-level metrics
    #node_metrics <- calculateNodeLevelMetrics(adjmat, true_adjmat, n_lay, traj_colnames)
    #write_csv(node_metrics, file.path(output_directory, "node_metrics.csv"))
    
  }, error = function(e) {
    print(paste0("Error for i = ", i, ": ", conditionMessage(e)))
  })
}


# Convert adjacency format to pcalg format (0/1 matrix) and a graphNEL object
# Our format: 2 = arrowhead toward this node, -2 = tail, 1 = undirected, 6 = bidirected
# pcalg format: amat[i,j] = 1 means edge from i to j
convert_to_pcalg_format <- function(adjmat) {
  n <- nrow(adjmat)
  pcalg_mat <- matrix(0, nrow = n, ncol = n)
  
  for (i in seq_len(n)) {
    for (j in seq_len(n)) {
      if (i == j) next
      
      val_ij <- adjmat[i, j]
      val_ji <- adjmat[j, i]
      
      # Directed edge i -> j: adjmat[i,j] = -2 (tail at i), adjmat[j,i] = 2 (arrow at j)
      if (val_ij == -2 && val_ji == 2) {
        pcalg_mat[i, j] <- 1
        pcalg_mat[j, i] <- 0
      }
    }
  }
  
  return(as(pcalg_mat, "graphNEL"))
}

# Convert pcalg CPDAG format back to our format
# pcalg: amat[i,j]=1, amat[j,i]=0 means i->j
# pcalg: amat[i,j]=1, amat[j,i]=1 means i--j (undirected)
convert_from_pcalg_format <- function(cpdag_graph) {
  cpdag_mat <- as(cpdag_graph, "matrix")
  n <- nrow(cpdag_mat)
  adjmat <- matrix(0, nrow = n, ncol = n)
  
  for (i in seq_len(n)) {
    for (j in seq_len(n)) {
      if (i >= j) next  # Only process upper triangle
      
      val_ij <- cpdag_mat[i, j]
      val_ji <- cpdag_mat[j, i]
      
      if (val_ij == 1 && val_ji == 0) {
        # Directed edge i -> j
        adjmat[i, j] <- -2  # tail at i
        adjmat[j, i] <- 2   # arrowhead at j
      } else if (val_ij == 0 && val_ji == 1) {
        # Directed edge j -> i
        adjmat[i, j] <- 2   # arrowhead at i
        adjmat[j, i] <- -2  # tail at j
      } else if (val_ij == 1 && val_ji == 1) {
        # Undirected edge i -- j
        adjmat[i, j] <- 1
        adjmat[j, i] <- 1
      }
    }
  }
  return(adjmat)
}

# Function to compute sparsity from adjacency matrix
compute_sparsity <- function(adjmat, n_nodes, n_layers, sparsity_option = "option2") {

  # Initialize all return values with defaults
  contemp_sparsity <- 0
  markovian_sparsity <- 0
  delayed_sparsity <- 0
  contemp_edges <- 0
  markovian_edges <- 0
  delayed_edges <- 0
  bidir_proportion <- 0
  delayed_possible <- 0

  if (sparsity_option == "option3" || sparsity_option == "option2") {
    # Contemporaneous block (top-left)
    contemp_block <- adjmat[1:n_nodes, 1:n_nodes]
    # Upper triangle only (excluding diagonal)
    contemp_upper <- contemp_block[upper.tri(contemp_block, diag = FALSE)]
    contemp_edges <- sum(contemp_upper != 0)
    contemp_possible <- length(contemp_upper)
    contemp_sparsity <- contemp_edges / contemp_possible

    # Count bidirected edges in contemporaneous block
    bidir_edges <- sum(contemp_upper == 6)
    # Proportion of bidirected among all contemporaneous edges
    bidir_proportion <- if (contemp_edges > 0) bidir_edges / contemp_edges else 0

    # Lag 1 block (top row, second block)
    markovian_edges <- 0
    markovian_possible <- 0
    if (n_layers > 1) {
      start_col <- n_nodes + 1
      end_col <- 2 * n_nodes
      lag1_block <- adjmat[1:n_nodes, start_col:end_col]
      markovian_edges <- sum(lag1_block != 0)
      markovian_possible <- length(lag1_block)
    }
    markovian_sparsity <- if (markovian_possible > 0) markovian_edges / markovian_possible else 0

    if (n_layers > 2) {
      if (sparsity_option == "option3") {
        # Delayed blocks (top row, from lag 2 onwards)
        delayed_edges <- 0
        delayed_possible <- 0
        for (lag in 3:n_layers) {
          start_col <- (lag - 1) * n_nodes + 1
          end_col <- lag * n_nodes
          lag_block <- adjmat[1:n_nodes, start_col:end_col]
          delayed_edges <- delayed_edges + sum(lag_block != 0)
          delayed_possible <- delayed_possible + length(lag_block)
        }
      }
      # option 2: time-collapse over delayed edges
      else if (sparsity_option == "option2") {
        delayed_edges <- 0
        delayed_possible <- 0

        # Create a binary matrix to track if an edge exists at any lag >= 2
        delayed_edge_exists <- matrix(FALSE, nrow = n_nodes, ncol = n_nodes)
        
        for (lag in 3:n_layers) {
          start_col <- (lag - 1) * n_nodes + 1
          end_col <- lag * n_nodes
          lag_block <- adjmat[1:n_nodes, start_col:end_col]
          
          # Update the delayed_edge_exists matrix
          delayed_edge_exists <- delayed_edge_exists | (lag_block != 0)
        }
        
        delayed_edges <- sum(delayed_edge_exists)
        delayed_possible <- n_nodes * n_nodes  # All possible edges from lag >= 2
      }
    }
    delayed_sparsity <- if (delayed_possible > 0) delayed_edges / delayed_possible else 0
  }

  # option 1: compute overall sparsity across all blocks in a time-collapsed manner (i.e. count each A -> B edge only once if it appears at any lag)
  if (sparsity_option == "option1") {
    total_edges <- 0
    total_possible <- 0
    
    # Create a binary matrix to track if an edge exists at any lag (including lag0)
    edge_exists <- matrix(FALSE, nrow = n_nodes, ncol = n_nodes)
    
    for (lag in 1:n_layers) {
      start_col <- (lag - 1) * n_nodes + 1
      end_col <- lag * n_nodes
      lag_block <- adjmat[1:n_nodes, start_col:end_col]
      edge_exists <- edge_exists | (lag_block != 0)
    }
    
    total_edges <- sum(edge_exists)
    total_possible <- n_nodes * n_nodes  # All possible edges across all lags
    
    overall_sparsity <- if (total_possible > 0) total_edges / total_possible else 0
    
    # For option 1, we will use overall_sparsity for all types of edges when generating random networks
    contemp_sparsity <- overall_sparsity
    markovian_sparsity <- overall_sparsity
    delayed_sparsity <- overall_sparsity
  
    # Still compute edge counts and bidir_proportion for reporting
    contemp_block <- adjmat[1:n_nodes, 1:n_nodes]
    contemp_upper <- contemp_block[upper.tri(contemp_block, diag = FALSE)]
    contemp_edges <- sum(contemp_upper != 0)
    bidir_edges <- sum(contemp_upper == 6)
    bidir_proportion <- if (contemp_edges > 0) bidir_edges / contemp_edges else 0
    
    if (n_layers > 1) {
      lag1_block <- adjmat[1:n_nodes, (n_nodes + 1):(2 * n_nodes)]
      markovian_edges <- sum(lag1_block != 0)
    }
    
    delayed_edges <- 0
    if (n_layers > 2) {
      for (lag in 3:n_layers) {
        start_col <- (lag - 1) * n_nodes + 1
        end_col <- lag * n_nodes
        lag_block <- adjmat[1:n_nodes, start_col:end_col]
        delayed_edges <- delayed_edges + sum(lag_block != 0)
      }
    }
  }
  
  return(list(
    contemp_sparsity = contemp_sparsity,
    markovian_sparsity = markovian_sparsity,
    delayed_sparsity = delayed_sparsity,
    contemp_edges = contemp_edges,
    markovian_edges = markovian_edges,
    delayed_edges = delayed_edges,
    bidir_proportion = bidir_proportion
  ))
}

generate_random_matrix <- function(node_list, n_layers, contemp_sparsity, markovian_sparsity, delayed_sparsity, sparsity_option = "option2", bidir_proportion = 0) {
  
  n_nodes <- length(node_list)
  
  if (sparsity_option == "option2" || sparsity_option == "option3") {
    mat_size <- n_nodes * n_layers
    
    # Create lagged labels
    lagged_labels <- unlist(
      lapply(seq_len(n_layers), function(layer_idx) paste0(node_list, "_lag", layer_idx - 1))
    )
    
    random_adjmat <- matrix(
      0,
      nrow = mat_size,
      ncol = mat_size,
      dimnames = list(lagged_labels, lagged_labels)
    )
    
    # Generate contemporaneous edges (top-left block, rows 1:n_nodes, cols 1:n_nodes)
    for (i in seq_len(n_nodes)) {
      for (j in seq_len(n_nodes)) {
        if (i >= j) next  # Upper triangle only, no self-loops
        
        if (runif(1) <= contemp_sparsity) {
          # Decide if this edge should be bidirected
          if (runif(1) <= bidir_proportion) {
            # Bidirected edge
            random_adjmat[i, j] <- 6
            random_adjmat[j, i] <- 6
          } else {
            # Directed edge (will be converted to CPDAG later)
            if (runif(1) < 0.5) {
              random_adjmat[i, j] <- -2
              random_adjmat[j, i] <- 2
            } else {
              random_adjmat[i, j] <- 2
              random_adjmat[j, i] <- -2
            }
          }
        }
      }
    }

    # Extract non-bidirected edges for CPDAG conversion
    contemp_block <- random_adjmat[1:n_nodes, 1:n_nodes]
    bidir_mask <- contemp_block == 6
    contemp_for_cpdag <- contemp_block
    contemp_for_cpdag[bidir_mask] <- 0
    
    if (any(contemp_for_cpdag != 0)) {
      pcalg_dag <- convert_to_pcalg_format(contemp_for_cpdag)
      cpdag_pcalg <- pcalg::dag2cpdag(pcalg_dag)
      cpdag_block <- convert_from_pcalg_format(cpdag_pcalg)
      final_contemp <- cpdag_block
      final_contemp[bidir_mask] <- 6
    } else {
      final_contemp <- contemp_block
    }
    
    random_adjmat[1:n_nodes, 1:n_nodes] <- final_contemp

    # Generate markovian edges (from lag1 to lag0)
    if (n_layers > 1) {
      for (i in seq_len(n_nodes)) {
        for (j in seq_len(n_nodes)) {
          col_idx <- n_nodes + j
          
          if (runif(1) <= markovian_sparsity) {
            random_adjmat[i, col_idx] <- -2
            random_adjmat[col_idx, i] <- 2
          }
        }
      }
    }
  
    # Generate delayed edges
    if (n_layers > 2) {
      if (sparsity_option == "option3") {
        for (lag_k in 2:(n_layers - 1)) {
          col_start <- lag_k * n_nodes + 1
          
          for (i in seq_len(n_nodes)) {
            for (j_offset in seq_len(n_nodes)) {
              j <- col_start + j_offset - 1
              
              if (runif(1) <= delayed_sparsity) {
                random_adjmat[i, j] <- -2
                random_adjmat[j, i] <- 2
              }
            }
          }
        }
      } else if (sparsity_option == "option2") {
        # Time-collapsed: only fill lag 2 block with collapsed sparsity
        col_start <- 2 * n_nodes + 1
        
        for (i in seq_len(n_nodes)) {
          for (j_offset in seq_len(n_nodes)) {
            j <- col_start + j_offset - 1
            
            if (runif(1) <= delayed_sparsity) {
              random_adjmat[i, j] <- -2
              random_adjmat[j, i] <- 2
            }
          }
        }
      }
    }
    
  } else if (sparsity_option == "option1") {
    # Generate a time-collapsed random adjacency matrix: n_nodes x n_nodes
    # Self-loops allowed, A->B and B->A are distinct (non-symmetric)
    
    if (contemp_sparsity != markovian_sparsity || contemp_sparsity != delayed_sparsity) {
      cat("Warning: For option 1, the computed sparsity values are not all equal.\n")
    }
    sparsity <- contemp_sparsity

    random_adjmat <- matrix(
      0,
      nrow = n_nodes,
      ncol = n_nodes,
      dimnames = list(node_list, node_list)
    )

    for (i in seq_len(n_nodes)) {
      for (j in seq_len(n_nodes)) {
        if (runif(1) <= sparsity) {
          # For time-collapsed, just mark as directed edge i -> j
          
          random_adjmat[i, j] <- -2
        }
      }
    }
  }
  
  return(random_adjmat)
}

# Function to convert adjacency matrix to edge summary dataframe
adjmat_to_edge_summary <- function(adjmat, node_list, n_layers) {
  n_nodes <- length(node_list)
  lagged_labels <- unlist(
    lapply(seq_len(n_layers), function(layer_idx) paste0(node_list, "_lag", layer_idx - 1))
  )
  
  edges <- list()
  
  # Process contemporaneous edges (upper triangle of top-left block)
  for (i in seq_len(n_nodes)) {
    for (j in seq_len(n_nodes)) {
      if (i >= j) next
      
      ort <- adjmat[i, j]
      if (ort != 0) {
        edges <- append(edges, list(data.frame(
          x = lagged_labels[i],
          y = lagged_labels[j],
          type = "P",
          ort_inferred = ort,
          sign = sample(c("+", "-"), 1),
          partial_correlation = round(runif(1, -1, 1), 3),
          info_shifted = round(runif(1, 0, 1), 3),
          info_cond = 1,
          cplx = 0,
          stringsAsFactors = FALSE
        )))
      }
    }
  }
  
  # Process lagged edges (upper-right blocks)
  if (n_layers > 1) {
    for (lag_k in 1:(n_layers - 1)) {
      col_start <- lag_k * n_nodes + 1
      
      for (i in seq_len(n_nodes)) {  # lag0 node
        for (j_offset in seq_len(n_nodes)) {  # lag_k node
          j <- col_start + j_offset - 1
          
          ort <- adjmat[i, j]
          if (ort != 0) {
            # x is the source (at lag_k), y is target (at lag0)
            edges <- append(edges, list(data.frame(
              x = lagged_labels[j],  # source at lag_k
              y = lagged_labels[i],  # target at lag0
              type = "P",
              ort_inferred = -ort,  # flip orientation for x->y format
              sign = sample(c("+", "-"), 1),
              partial_correlation = round(runif(1, -1, 1), 3),
              info_shifted = round(runif(1, 0, 1), 3),
              info_cond = 1,
              cplx = 0,
              stringsAsFactors = FALSE
            )))
          }
        }
      }
    }
  }
  
  if (length(edges) > 0) {
    return(bind_rows(edges))
  } else {
    return(data.frame(
      x = character(),
      y = character(),
      type = character(),
      ort_inferred = numeric(),
      sign = character(),
      partial_correlation = numeric(),
      info_shifted = numeric(),
      info_cond = numeric(),
      cplx = numeric()
    ))
  }
}

# Helper function to compare edges at a specific position
# Returns: "TP", "TN", "FP", "FN", or "MO"
classify_edge <- function(test_val, true_val) {
  if (test_val == true_val) {
    if (true_val != 0) {
      return("TP")
    } else {
      return("TN")
    }
  } else {
    if (true_val != 0) {
      if (test_val != 0) {
        return("MO")
      } else {
        return("FN")
      }
    } else {
      return("FP")
    }
  }
}

calculate_confusion_matrix <- function(test_adjmat, true_adjmat, n_layers, sparsity_option) {
  # Pad true_adjmat if test is larger
  dim_test <- dim(test_adjmat)
  dim_true <- dim(true_adjmat)
  if (dim_test[1] > dim_true[1]) {
    extra <- dim_test[1] - dim_true[1]
    col_names <- colnames(true_adjmat)
    zero_matrix_bottom <- matrix(0, nrow = extra, ncol = ncol(true_adjmat))
    colnames(zero_matrix_bottom) <- col_names
    true_adjmat <- rbind(true_adjmat, zero_matrix_bottom)
    
    row_names <- rownames(true_adjmat)
    zero_matrix_right <- matrix(0, nrow = nrow(true_adjmat), ncol = extra)
    rownames(zero_matrix_right) <- row_names
    true_adjmat <- cbind(true_adjmat, zero_matrix_right)
  }
  
  # For option 2, also pad/truncate true_adjmat columns to match test_adjmat
  # since test only has up to lag 2 block for delayed edges
  if (sparsity_option == "option2" && dim_test[2] < dim_true[2]) {
    # Time-collapse the true adjmat's delayed region into the lag 2 block position
    n <- dim_test[1]
    m <- n %/% n_layers  # This should use the test's n_layers
    
    # But we need the true adjmat's original n_layers
    true_n_layers <- dim_true[2] %/% m
    
    if (true_n_layers > 2) {
      # Collapse true delayed blocks (lag 2+) into a single block
      true_delayed_collapsed <- matrix(0, nrow = m, ncol = m)
      for (lag_k in 2:(true_n_layers - 1)) {
        col_start <- lag_k * m + 1
        col_end <- (lag_k + 1) * m
        lag_block <- true_adjmat[1:m, col_start:col_end]
        # Keep first non-zero value found
        true_delayed_collapsed <- ifelse(true_delayed_collapsed != 0, true_delayed_collapsed,
                                         ifelse(lag_block != 0, lag_block, 0))
      }
      
      # Reconstruct true_adjmat to match test dimensions
      new_true <- matrix(0, nrow = dim_test[1], ncol = dim_test[2])
      # Copy contemporaneous and markovian blocks
      new_true[1:dim_test[1], 1:min(2*m, dim_test[2])] <- true_adjmat[1:dim_test[1], 1:min(2*m, dim_test[2])]
      # Insert collapsed delayed block
      if (dim_test[2] >= 3 * m) {
        new_true[1:m, (2*m+1):(3*m)] <- true_delayed_collapsed
      }
      true_adjmat <- new_true
    }
  }
  
  n <- nrow(test_adjmat)
  m <- n %/% n_layers  # number of nodes per layer
  
  # Determine the true adjmat's n_layers (may differ from test's n_layers)
  true_n_layers_effective <- ncol(true_adjmat) %/% m
  
  # Initialize counters for all categories
  # Time-unfolded (total)
  TP <- 0; TN <- 0; FP <- 0; FN <- 0; MO <- 0
  # Instantaneous (lag0, contemporaneous)
  TP_I <- 0; TN_I <- 0; FP_I <- 0; FN_I <- 0; MO_I <- 0
  # Markovian (lag1)
  TP_M <- 0; TN_M <- 0; FP_M <- 0; FN_M <- 0; MO_M <- 0
  # Delayed (lag2+)
  TP_D <- 0; TN_D <- 0; FP_D <- 0; FN_D <- 0; MO_D <- 0
  
  # --- Instantaneous block (upper triangle of top-left m x m block) ---
  for (i in seq_len(m)) {
    for (j in seq_len(m)) {
      if (i >= j) next  # upper triangle only, no diagonal
      
      result <- classify_edge(test_adjmat[i, j], true_adjmat[i, j])
      if (result == "TP") { TP_I <- TP_I + 1 }
      else if (result == "TN") { TN_I <- TN_I + 1 }
      else if (result == "FP") { FP_I <- FP_I + 1 }
      else if (result == "FN") { FN_I <- FN_I + 1 }
      else if (result == "MO") { MO_I <- MO_I + 1 }
    }
  }
  
  # --- Markovian block (lag1: rows 1:m, cols (m+1):(2m)) ---
  if (n_layers > 1) {
    col_start <- m + 1
    col_end <- 2 * m
    for (i in seq_len(m)) {
      for (j in col_start:col_end) {
        result <- classify_edge(test_adjmat[i, j], true_adjmat[i, j])
        if (result == "TP") { TP_M <- TP_M + 1 }
        else if (result == "TN") { TN_M <- TN_M + 1 }
        else if (result == "FP") { FP_M <- FP_M + 1 }
        else if (result == "FN") { FN_M <- FN_M + 1 }
        else if (result == "MO") { MO_M <- MO_M + 1 }
      }
    }
  }
  
  # --- Delayed blocks (lag2+: rows 1:m, cols from (2m+1) onwards) ---
  if (n_layers > 2) {
    for (lag_k in 2:(n_layers - 1)) {
      col_start <- lag_k * m + 1
      col_end <- (lag_k + 1) * m
      for (i in seq_len(m)) {
        for (j in col_start:col_end) {
          result <- classify_edge(test_adjmat[i, j], true_adjmat[i, j])
          if (result == "TP") { TP_D <- TP_D + 1 }
          else if (result == "TN") { TN_D <- TN_D + 1 }
          else if (result == "FP") { FP_D <- FP_D + 1 }
          else if (result == "FN") { FN_D <- FN_D + 1 }
          else if (result == "MO") { MO_D <- MO_D + 1 }
        }
      }
    }
  }
  
  # Aggregate time-unfolded totals
  TP <- TP_I + TP_M + TP_D
  TN <- TN_I + TN_M + TN_D
  FP <- FP_I + FP_M + FP_D
  FN <- FN_I + FN_M + FN_D
  MO <- MO_I + MO_M + MO_D
  
  # --- Time-collapsed evaluation ---
  # Use same collapsing logic as option1: collapse all lags into m x m
  # with instantaneous reflection rules and first-non-zero priority
  
  # Time-collapse TRUE adjmat
  true_collapsed <- matrix(0, nrow = m, ncol = m)
  
  # Lag 0 (instantaneous block): upper triangle with reflection rules
  lag0_block_true <- true_adjmat[1:m, 1:m]
  for (i in seq_len(m)) {
    for (j in seq_len(m)) {
      if (i >= j) next
      val <- lag0_block_true[i, j]
      if (val == 1) {
        true_collapsed[i, j] <- 1
        true_collapsed[j, i] <- 1
      } else if (val == 6) {
        true_collapsed[i, j] <- 6
        true_collapsed[j, i] <- 6
      } else if (val == -2) {
        true_collapsed[i, j] <- -2
      } else if (val == 2) {
        true_collapsed[j, i] <- -2
      }
    }
  }
  
  # Lag >= 1: full m x m blocks, first non-zero takes precedence
  for (lag_k in 1:(true_n_layers_effective - 1)) {
    start_col <- lag_k * m + 1
    end_col <- (lag_k + 1) * m
    if (end_col > ncol(true_adjmat)) break
    lag_block <- true_adjmat[1:m, start_col:end_col]
    for (i in seq_len(m)) {
      for (j in seq_len(m)) {
        if (true_collapsed[i, j] == 0 && lag_block[i, j] != 0) {
          true_collapsed[i, j] <- lag_block[i, j]
        }
      }
    }
  }
  
  # Time-collapse TEST adjmat
  test_collapsed <- matrix(0, nrow = m, ncol = m)
  
  lag0_block_test <- test_adjmat[1:m, 1:m]
  for (i in seq_len(m)) {
    for (j in seq_len(m)) {
      if (i >= j) next
      val <- lag0_block_test[i, j]
      if (val == 1) {
        test_collapsed[i, j] <- 1
        test_collapsed[j, i] <- 1
      } else if (val == 6) {
        test_collapsed[i, j] <- 6
        test_collapsed[j, i] <- 6
      } else if (val == -2) {
        test_collapsed[i, j] <- -2
      } else if (val == 2) {
        test_collapsed[j, i] <- -2
      }
    }
  }
  
  for (lag_k in 1:(n_layers - 1)) {
    start_col <- lag_k * m + 1
    end_col <- (lag_k + 1) * m
    if (end_col > ncol(test_adjmat)) break
    lag_block <- test_adjmat[1:m, start_col:end_col]
    for (i in seq_len(m)) {
      for (j in seq_len(m)) {
        if (test_collapsed[i, j] == 0 && lag_block[i, j] != 0) {
          test_collapsed[i, j] <- lag_block[i, j]
        }
      }
    }
  }
  
  # Cell-by-cell comparison over ALL m x m cells (including diagonal)
  TP_tc <- 0; TN_tc <- 0; FP_tc <- 0; FN_tc <- 0; MO_tc <- 0
  for (i in seq_len(m)) {
    for (j in seq_len(m)) {
      result <- classify_edge(test_collapsed[i, j], true_collapsed[i, j])
      if (result == "TP") { TP_tc <- TP_tc + 1 }
      else if (result == "TN") { TN_tc <- TN_tc + 1 }
      else if (result == "FP") { FP_tc <- FP_tc + 1 }
      else if (result == "FN") { FN_tc <- FN_tc + 1 }
      else if (result == "MO") { MO_tc <- MO_tc + 1 }
    }
  }
  
  # --- Delayed (lag >= 2) Time-collapsed evaluation ---
  # Time-collapse only lag >= 2 blocks using first-non-zero priority
  # Iterate over ALL m x m cells (A->B and B->A are distinct)
  
  true_delayed_collapsed <- matrix(0, nrow = m, ncol = m)
  test_delayed_collapsed <- matrix(0, nrow = m, ncol = m)
  
  # Collapse true delayed blocks (lag >= 2)
  for (lag_k in 2:(true_n_layers_effective - 1)) {
    start_col <- lag_k * m + 1
    end_col <- (lag_k + 1) * m
    if (end_col > ncol(true_adjmat)) break
    lag_block <- true_adjmat[1:m, start_col:end_col]
    for (i in seq_len(m)) {
      for (j in seq_len(m)) {
        if (true_delayed_collapsed[i, j] == 0 && lag_block[i, j] != 0) {
          true_delayed_collapsed[i, j] <- lag_block[i, j]
        }
      }
    }
  }
  
  # Collapse test delayed blocks (lag >= 2)
  for (lag_k in 2:(n_layers - 1)) {
    start_col <- lag_k * m + 1
    end_col <- (lag_k + 1) * m
    if (end_col > ncol(test_adjmat)) break
    lag_block <- test_adjmat[1:m, start_col:end_col]
    for (i in seq_len(m)) {
      for (j in seq_len(m)) {
        if (test_delayed_collapsed[i, j] == 0 && lag_block[i, j] != 0) {
          test_delayed_collapsed[i, j] <- lag_block[i, j]
        }
      }
    }
  }
  
  # Cell-by-cell comparison over ALL m x m cells
  TP_D_tc <- 0; TN_D_tc <- 0; FP_D_tc <- 0; FN_D_tc <- 0; MO_D_tc <- 0
  for (i in seq_len(m)) {
    for (j in seq_len(m)) {
      result <- classify_edge(test_delayed_collapsed[i, j], true_delayed_collapsed[i, j])
      if (result == "TP") { TP_D_tc <- TP_D_tc + 1 }
      else if (result == "TN") { TN_D_tc <- TN_D_tc + 1 }
      else if (result == "FP") { FP_D_tc <- FP_D_tc + 1 }
      else if (result == "FN") { FN_D_tc <- FN_D_tc + 1 }
      else if (result == "MO") { MO_D_tc <- MO_D_tc + 1 }
    }
  }
  
  # Return all counts as a single data.frame
  data.frame(
    # Time-unfolded
    TP = TP, TN = TN, FP = FP, FN = FN, MO = MO,
    # Time-collapsed
    TP_tc = TP_tc, TN_tc = TN_tc, FP_tc = FP_tc, FN_tc = FN_tc, MO_tc = MO_tc,
    # Instantaneous
    TP_I = TP_I, TN_I = TN_I, FP_I = FP_I, FN_I = FN_I, MO_I = MO_I,
    # Markovian
    TP_M = TP_M, TN_M = TN_M, FP_M = FP_M, FN_M = FN_M, MO_M = MO_M,
    # Delayed
    TP_D = TP_D, TN_D = TN_D, FP_D = FP_D, FN_D = FN_D, MO_D = MO_D,
    # Delayed Time-collapsed
    TP_D_tc = TP_D_tc, TN_D_tc = TN_D_tc, FP_D_tc = FP_D_tc, FN_D_tc = FN_D_tc, MO_D_tc = MO_D_tc
  )
}

calculate_confusion_matrix_collapsed <- function(test_adjmat, true_adjmat, n_nodes, n_layers) {
  # ---------------------------------------------------------------
  # Step 1: Time-collapse the TRUE adjacency matrix into n_nodes x n_nodes
  # ---------------------------------------------------------------
  # Priority: lowest lag first (lag 0 takes precedence over lag 1, etc.)
  # We build the collapsed matrix starting from lag 0.
  
  true_collapsed <- matrix(0, nrow = n_nodes, ncol = n_nodes)
  
  # --- Lag 0 (instantaneous block): upper triangle with reflection rules ---
  lag0_block <- true_adjmat[1:n_nodes, 1:n_nodes]
  
  for (i in seq_len(n_nodes)) {
    for (j in seq_len(n_nodes)) {
      if (i >= j) next  # upper triangle only, no diagonal
      
      val <- lag0_block[i, j]
      
      if (val == 1) {
        # Undirected: both cells get 1
        true_collapsed[i, j] <- 1
        true_collapsed[j, i] <- 1
      } else if (val == 6) {
        # Bidirected: both cells get 6
        true_collapsed[i, j] <- 6
        true_collapsed[j, i] <- 6
      } else if (val == -2) {
        # Directed i -> j: [i,j] = -2, [j,i] = 0
        true_collapsed[i, j] <- -2
        # true_collapsed[j, i] remains 0
      } else if (val == 2) {
        # Directed j -> i: [i,j] = 0, [j,i] = -2
        # true_collapsed[i, j] remains 0
        true_collapsed[j, i] <- -2
      }
    }
  }
  
  # --- Lag >= 1 blocks: full n_nodes x n_nodes, keep first non-zero (lowest lag) ---
  if (n_layers > 1) {
    for (lag in 2:n_layers) {  # lag index 2 = lag 1 in 1-based
      start_col <- (lag - 1) * n_nodes + 1
      end_col <- lag * n_nodes
      
      if (end_col > ncol(true_adjmat)) break
      
      lag_block <- true_adjmat[1:n_nodes, start_col:end_col]
      
      for (i in seq_len(n_nodes)) {
        for (j in seq_len(n_nodes)) {
          # Only fill if not already occupied (lower lag takes precedence)
          if (true_collapsed[i, j] == 0 && lag_block[i, j] != 0) {
            true_collapsed[i, j] <- lag_block[i, j]
          }
        }
      }
    }
  }
  
  # ---------------------------------------------------------------
  # Step 2: Time-collapse the TEST adjacency matrix into n_nodes x n_nodes
  # ---------------------------------------------------------------
  # The test_adjmat for option1 is ALREADY n_nodes x n_nodes, so no collapsing needed.
  # But we need to handle the case where it might be time-unfolded.
  
  if (nrow(test_adjmat) == n_nodes && ncol(test_adjmat) == n_nodes) {
    test_collapsed <- test_adjmat
  } else {
    # Test is time-unfolded: collapse using same rules
    test_n_layers <- nrow(test_adjmat) %/% n_nodes
    test_collapsed <- matrix(0, nrow = n_nodes, ncol = n_nodes)
    
    # Lag 0 (instantaneous block): upper triangle with reflection rules
    test_lag0 <- test_adjmat[1:n_nodes, 1:n_nodes]
    
    for (i in seq_len(n_nodes)) {
      for (j in seq_len(n_nodes)) {
        if (i >= j) next
        
        val <- test_lag0[i, j]
        
        if (val == 1) {
          test_collapsed[i, j] <- 1
          test_collapsed[j, i] <- 1
        } else if (val == 6) {
          test_collapsed[i, j] <- 6
          test_collapsed[j, i] <- 6
        } else if (val == -2) {
          test_collapsed[i, j] <- -2
        } else if (val == 2) {
          test_collapsed[j, i] <- -2
        }
      }
    }
    
    # Lag >= 1 blocks
    if (test_n_layers > 1) {
      for (lag in 2:test_n_layers) {
        start_col <- (lag - 1) * n_nodes + 1
        end_col <- lag * n_nodes
        
        if (end_col > ncol(test_adjmat)) break
        
        lag_block <- test_adjmat[1:n_nodes, start_col:end_col]
        
        for (i in seq_len(n_nodes)) {
          for (j in seq_len(n_nodes)) {
            if (test_collapsed[i, j] == 0 && lag_block[i, j] != 0) {
              test_collapsed[i, j] <- lag_block[i, j]
            }
          }
        }
      }
    }
  }
  
  # ---------------------------------------------------------------
  # Step 3: Cell-by-cell comparison over ALL n_nodes x n_nodes cells
  # ---------------------------------------------------------------
  TP <- 0; TN <- 0; FP <- 0; FN <- 0; MO <- 0
  
  for (i in seq_len(n_nodes)) {
    for (j in seq_len(n_nodes)) {
      test_val <- test_collapsed[i, j]
      true_val <- true_collapsed[i, j]
      
      result <- classify_edge(test_val, true_val)
      if (result == "TP") { TP <- TP + 1 }
      else if (result == "TN") { TN <- TN + 1 }
      else if (result == "FP") { FP <- FP + 1 }
      else if (result == "FN") { FN <- FN + 1 }
      else if (result == "MO") { MO <- MO + 1 }
    }
  }
  
  # For option 1, there's no meaningful separation into I/M/D categories
  data.frame(
    TP = 0, TN = 0, FP = 0, FN = 0, MO = 0,
    TP_tc = TP, TN_tc = TN, FP_tc = FP, FN_tc = FN, MO_tc = MO,
    TP_I = 0, TN_I = 0, FP_I = 0, FN_I = 0, MO_I = 0,
    TP_M = 0, TN_M = 0, FP_M = 0, FN_M = 0, MO_M = 0,
    TP_D = 0, TN_D = 0, FP_D = 0, FN_D = 0, MO_D = 0,
    TP_D_tc = 0, TN_D_tc = 0, FP_D_tc = 0, FN_D_tc = 0, MO_D_tc = 0
  )
}

# Helper to compute metrics for a single category
compute_category_metrics <- function(tp, tn, fp, fn, mo) {
  tp_skel <- tp + mo
  fp_ori <- fp + mo
  
  # Oriented metrics

if ((tp + fp_ori) > 0 && (tp + fn) > 0) {
    prec <- tp / (tp + fp_ori)
    recall <- tp / (tp + fn)
  } else {
    prec <- 0
    recall <- 0
  }
  
  if ((prec + recall) > 0) {
    fscore <- (2 * prec * recall) / (prec + recall)
  } else {
    fscore <- 0
  }
  
  # Skeleton metrics
  if ((tp_skel + fp) > 0 && (tp_skel + fn) > 0) {
    prec_skel <- tp_skel / (tp_skel + fp)
    recall_skel <- tp_skel / (tp_skel + fn)
  } else {
    prec_skel <- 0
    recall_skel <- 0
  }
  
  if ((prec_skel + recall_skel) > 0) {
    fscore_skel <- (2 * prec_skel * recall_skel) / (prec_skel + recall_skel)
  } else {
    fscore_skel <- 0
  }
  
  list(
    prec = prec, recall = recall, fscore = fscore,
    prec_skel = prec_skel, recall_skel = recall_skel, fscore_skel = fscore_skel
  )
}

performance_metrics <- function(conf_mat) {
  # Time-unfolded
  m_unfolded <- compute_category_metrics(
    conf_mat$TP, conf_mat$TN, conf_mat$FP, conf_mat$FN, conf_mat$MO
  )
  
  # Time-collapsed
  m_tc <- compute_category_metrics(
    conf_mat$TP_tc, conf_mat$TN_tc, conf_mat$FP_tc, conf_mat$FN_tc, conf_mat$MO_tc
  )
  
  # Instantaneous
  m_I <- compute_category_metrics(
    conf_mat$TP_I, conf_mat$TN_I, conf_mat$FP_I, conf_mat$FN_I, conf_mat$MO_I
  )
  
  # Markovian
  m_M <- compute_category_metrics(
    conf_mat$TP_M, conf_mat$TN_M, conf_mat$FP_M, conf_mat$FN_M, conf_mat$MO_M
  )
  
  # Delayed
  m_D <- compute_category_metrics(
    conf_mat$TP_D, conf_mat$TN_D, conf_mat$FP_D, conf_mat$FN_D, conf_mat$MO_D
  )
  
  # Delayed Time-collapsed
  m_D_tc <- compute_category_metrics(
    conf_mat$TP_D_tc, conf_mat$TN_D_tc, conf_mat$FP_D_tc, conf_mat$FN_D_tc, conf_mat$MO_D_tc
  )
  
  data.frame(
    # Time-unfolded
    prec = m_unfolded$prec, recall = m_unfolded$recall, fscore = m_unfolded$fscore,
    prec_skel = m_unfolded$prec_skel, recall_skel = m_unfolded$recall_skel, fscore_skel = m_unfolded$fscore_skel,
    # Time-collapsed
    prec_tc = m_tc$prec, recall_tc = m_tc$recall, fscore_tc = m_tc$fscore,
    prec_skel_tc = m_tc$prec_skel, recall_skel_tc = m_tc$recall_skel, fscore_skel_tc = m_tc$fscore_skel,
    # Instantaneous
    prec_I = m_I$prec, recall_I = m_I$recall, fscore_I = m_I$fscore,
    prec_skel_I = m_I$prec_skel, recall_skel_I = m_I$recall_skel, fscore_skel_I = m_I$fscore_skel,
    # Markovian
    prec_M = m_M$prec, recall_M = m_M$recall, fscore_M = m_M$fscore,
    prec_skel_M = m_M$prec_skel, recall_skel_M = m_M$recall_skel, fscore_skel_M = m_M$fscore_skel,
    # Delayed
    prec_D = m_D$prec, recall_D = m_D$recall, fscore_D = m_D$fscore,
    prec_skel_D = m_D$prec_skel, recall_skel_D = m_D$recall_skel, fscore_skel_D = m_D$fscore_skel,
    # Delayed Time-collapsed
    prec_D_tc = m_D_tc$prec, recall_D_tc = m_D_tc$recall, fscore_D_tc = m_D_tc$fscore,
    prec_skel_D_tc = m_D_tc$prec_skel, recall_skel_D_tc = m_D_tc$recall_skel, fscore_skel_D_tc = m_D_tc$fscore_skel
  )
}

