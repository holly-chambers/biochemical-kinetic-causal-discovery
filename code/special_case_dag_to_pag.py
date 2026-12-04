import numpy as np

def special_case_dag_to_pag(x, K, hidden_vars):
    """
    Constructs the PAG adjacency matrix using the method from supplementary materials of the paper.
    This creates a summary of the causal structure for observed variables, incorporating
    time lags up to tau=2 (though for this case, the tau=2 block may be repeated up to tau_max).
    
    Parameters:
        x (list or sp.Matrix): List of all variable names (state space).
        K (np.ndarray or sp.Matrix): Jacobian matrix J_ij = df_i/dx_j (n_vars x n_vars).
        hidden_vars (list): List of names of hidden variables.
        
    Returns:
        np.ndarray: The constructed adjacency matrix for observed variables (size 3*n_obs x 3*n_obs).
        list: List of observed variable names.
    """
    # Convert x to string list
    x_strs = [str(var) for var in x]
    
    # Identify indices
    hidden_set = set(str(v) for v in hidden_vars)
    obs_indices = [i for i, name in enumerate(x_strs) if name not in hidden_set]
    hidden_indices = [i for i, name in enumerate(x_strs) if name in hidden_set]
    
    obs_vars = [x_strs[i] for i in obs_indices]
    n_obs = len(obs_indices)
    
    # K matrix: K[i, j] is effect of j on i.
    # Convert nonzero entries to 1 (handling both symbolic and numeric K)
    rows, cols = K.shape
    K_bin = np.zeros((rows, cols), dtype=int)
    
    for i in range(rows):
        for j in range(cols):
            el = K[i, j]
            try:
                # Attempt to treat as numeric
                val = float(el)
                if abs(val) > 1e-15:
                    K_bin[i, j] = 1
            except (TypeError, ValueError):
                # It is symbolic, treat nonzero symbolic expressions as 1
                if el != 0:
                    K_bin[i, j] = 1
    
    # Extract blocks
    # Kss: obs (rows) x obs (cols)
    Kss = K_bin[np.ix_(obs_indices, obs_indices)]
    # Ksb: obs (rows) x hidden (cols)
    Ksb = K_bin[np.ix_(obs_indices, hidden_indices)]
    # Kbs: hidden (rows) x obs (cols)
    Kbs = K_bin[np.ix_(hidden_indices, obs_indices)]

    
    # Helper functions for boolean matrix operations
    def bool_prod(A, B):
        return ((A @ B) != 0).astype(int)
        
    def or_mat(mats):
        res = mats[0].copy()

        for m in mats[1:]:
            # if any entry is 1 in either matrix, set to 1
            res = np.logical_or(res, m)
        return res.astype(int)
        
    def remove_diag(M):
        M_out = M.copy()

        # Set diagonal to 0
        np.fill_diagonal(M_out, 0)
        return M_out

    # lag 0 links A_{t, t} (from confounders)
    Ksb_Ksbt = bool_prod(Ksb, Ksb.T)
    AttSS = remove_diag(Ksb_Ksbt)

    # print("lag 0 links (AttSS):")
    # print(AttSS)
    
    # lag 1 links A_{t, t-1} (from original subnetwork and confounders)
    Att1SS = or_mat([Kss, Ksb_Ksbt])
    # print("lag 1 links (Att1SS):")
    # print(Att1SS)

    # lag > 1 links A_{t, t-tau}
    # Identify observed nodes that have at least one hidden parent.
    has_hidden_parent = (np.sum(Ksb, axis=1) != 0).astype(int)
    # print the names of the nodes that have hidden parents
    hidden_parent_nodes = [obs_vars[i] for i in range(n_obs) if has_hidden_parent[i] == 1]
    print("Observed nodes with hidden parents (boundary nodes):", hidden_parent_nodes)
    diag_boundary = np.diag(has_hidden_parent)
    
    term1 = bool_prod(Ksb, Kbs)
    term2 = Ksb_Ksbt
    term3 = bool_prod(diag_boundary, Kss)
    AtDeltatSS = or_mat([term1, term2, term3])
    # print("lag > 1 links (AtDeltatSS):")
    # print(AtDeltatSS)
    
    # --- Construct Full Adjacency Matrix ---
    # Structure: [ t, t-1, t-2 ]
    tau_max = 2
    adj_dim = n_obs * (tau_max + 1)
    adj = np.zeros((adj_dim, adj_dim), dtype=int)
    
    # 1. Fill t-t interactions (undirected edges, Symbol 1)
    rows, cols = np.where(AttSS == 1)
    for i, j in zip(rows, cols):
        adj[i, j] = 1
        
    # 2. Fill t-(t-1) interactions (Symbol 2/-2 for directed <-/->)
    # Att1SS[i, j] = 1 => Edge from j(t-1) to i(t)
    # Target: i (0..n_obs), Source: j + n_obs
    rows, cols = np.where(Att1SS == 1)
    for i, j in zip(rows, cols):
        target = i
        source = j + n_obs
        # Arrow source -> target
        adj[target, source] = -2 # Incoming to target
        adj[source, target] = 2  # Outgoing from source
        
    # 3. Fill t-(t-2) interactions
    # AtDeltatSS[i, j] = 1 => Edge from j(t-2) to i(t)
    rows, cols = np.where(AtDeltatSS == 1)
    for i, j in zip(rows, cols):
        target = i
        source = j + 2 * n_obs
        adj[target, source] = -2
        adj[source, target] = 2
        
    return adj, obs_vars