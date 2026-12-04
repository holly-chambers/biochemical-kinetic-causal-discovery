using ArgParse
using Distributions
using DifferentialEquations
using ForwardDiff
using LinearAlgebra
using NLsolve
using CSV 
using DataFrames
using Random

function parse_commandline()
    s = ArgParseSettings()

    @add_arg_table s begin
        "--S"
            help="Path to the the S matrix csv file"
            required=true
            arg_type=String

        "--f"
            help="Path to the f vector csv file"
            required=true
            arg_type=String

        "--x"
            help="Path to the csv file with the variable names"
            required=true
            arg_type=String

        "--modelname"
            help="Name of the model"
            required=false
            default="newmodel"
            arg_type=String

        "--params"
            help="Path to the csv file with the parameter values"
            #required=true
            required=false
            default=nothing

        "--vol"
            help="Volume of the system, to be used to scale noise amplitude"
            required=true
            default="1"
            arg_type=String

        "--exp"
            help="Experiment number of parameter set"
            required=true
            arg_type=Int64

        "--seed"
            help="Seed for the random number generator"
            required=false
            default=1234
            arg_type=Int64

        "--linearised"
            help="Option to use linearised model"
            required=false
            default=false
            arg_type=Bool

        "--samprate"
            help="Sampling rate for the simulation (saveat argument to solve SDE)"
            required=true
            arg_type=Float64

        "--solveat"
            help="Time step for the simulation"
            required=false
            default=1e-5
            arg_type=Float64

        "--M"
            help="Total number of samples for the simulation"
            required=true
            arg_type=Int64

        "--output"
            help="Path to the output directory"
            required=true
            arg_type=String

        "--steady_state"
            help="Path to the csv file with the steady state values"
            required=false
            default=nothing
            arg_type=String

        "--initial_conditions"
            help="Path to the csv file with the initial conditions"
            required=false
            default=nothing
            arg_type=String

        "--extrinsic_noise"
            help="Comma-separated variable names and variance for extrinsic noise"
            required=false
            arg_type=String
            default=nothing

        "--nonnegative"
            help="Prevent negative states for the nonlinear model"
            required=false
            default=false
            arg_type=Bool

        "--generate_params"
            help="Generate random parameters for the model"
            required=false
            default=false
            arg_type=Bool
    end

    return parse_args(s)
end
    
function parse_volume(input)
    if startswith(input, "0") && length(input) > 1
        value = parse(Float64, "0." * input[2:end])  
    else
        value = parse(Int, input) 
    end
    return input, value 
end

# Defining the functions to be used
"""
    replace_vars(expr, x_indices, params)

Recursively replaces variables in an expression with corresponding values from `x_indices` and `params`.

# Arguments
- `expr::Union{Symbol, Number, Expr}`: The expression in which variables are to be replaced.
- `x_indices::Dict{String, Int}`: A dictionary mapping variable names to their indices in the array `x`.
- `params::Dict{String, Any}`: A dictionary mapping parameter names to their values.

# Returns
- `Union{Symbol, Number, Expr}`: The modified expression with variables replaced by their corresponding values or indices.

# Details
- If `expr` is a `Symbol` and its name is found in `x_indices`, it is replaced with `x[idx]` where `idx` is the index from `x_indices`.
- If `expr` is a `Symbol` and its name is found in `params`, it is replaced with `params[var_name]`.
- If `expr` is a `Symbol` but not found in either `x_indices` or `params`, it is assumed to be a built-in function and is returned as is.
- If `expr` is a `Number`, it is returned as is.
- If `expr` is an `Expr`, the function is called recursively on its arguments.
"""
function replace_vars(expr, x_indices, params)
    if isa(expr, Symbol)
        var_name = string(expr)
        if haskey(x_indices, var_name)
            idx = x_indices[var_name]
            return :( x[$idx] )
        elseif haskey(params, var_name)
            return :( params[$(var_name)] )
        else
            return expr # Assume it is a built-in function
        end
    elseif isa(expr, Number)
        return expr
    elseif isa(expr, Expr)
        new_args = [replace_vars(arg, x_indices, params) for arg in expr.args]
        return Expr(expr.head, new_args...)
    else
        return expr
    end
end

"""
    parse_propensity_functions(f_str::Vector{String}, x_indices::Dict{String, Int}, params::Dict{String, Any}) -> Vector{Function}

Parse a list of propensity function strings, replace variables and parameters, and return a list of functions.

# Arguments
- `f_str::Vector{String}`: A vector of strings, each representing a propensity function.
- `x_indices::Dict{String, Int}`: A dictionary mapping variable names to their indices in the array `x`.
- `params::Dict{String, Any}`: A dictionary mapping parameter names to their values.

# Returns
- `Vector{Function}`: A vector of functions, each taking `x` (state variables) and `params` (parameters) as arguments and returning the evaluated propensity.
"""
function parse_propensity_functions(f_str, x_indices, params)
    f_functions = []
    for f in f_str
        # Parse the expression
        expr = Meta.parse(f)
        # Replace variables and parameters
        expr_modified = replace_vars(expr, x_indices, params)
        # Create a function of x and params
        func = eval(:( (x, params) -> $(expr_modified) ))
        push!(f_functions, func)
    end
    return f_functions
end

# Defining the drift and diffusion functions for the SDEs
# Define drift and diffusion for the linearised models
# Define the function to compute Sf(x)
function Sf(x)
    f_values = [f(x, params) for f in f_functions]
    return S * f_values
end

function linear_drift!(du, u, params, t)
    # Compute the linearised drift: du/dt = J * (u - steady_state)
    du .= J * u
end

function linear_diffusion!(du, u, params, t)
    epsilon = 1/volume
    du .= sqrt(epsilon) .* (S .* sqrt_f_values')
end

# Define drift and diffusion for the nonlinear models
function nonlinear_drift!(du, u, params, t)
    # Evaluate propensity functions
    f_values = [f(u, params) for f in f_functions]
    # Compute du/dt = S * f_values
    du .= S * f_values
end

function nonlinear_diffusion!(du, u, params, t)
    # Evaluate the propensity functions at the current state
    f_values = [f(u, params) for f in f_functions]
    # Compute the square roots of the propensities
    sqrt_f_values = sqrt.(f_values)
    epsilon = 1/volume
    # Initialize du to zeros
    du .= sqrt(epsilon) .* (S .* sqrt_f_values')
end

function select_model_functions(linearised)
    if linearised
        return linear_drift!, linear_diffusion!
    else
        return nonlinear_drift!, nonlinear_diffusion!
    end
end

function find_steady_state(params; ntries=10)
    roots = []
    for i in 1:ntries
        guess = rand(length(x_str)) .+ 0.5  # random positive guess
        try
            result = nlsolve(
                (F, u) -> nonlinear_drift!(F, u, params, 0.0),
                guess
            )   

            if converged(result) &&
                all(result.zero .> 0) &&
                norm(result.f) < 1e-8
                 push!(roots, result.zero)
            end
        catch
            # ignore failed attempts
        end
    end
    if !isempty(roots)
        return roots[1] 
    else
        println("No positive steady state found.")
        return nothing
    end
end

function steady_state_df(steady_state)
    return DataFrame(steady_state', x_str)
end

# Add random_numbers[iter] to each variable in extrinsic_vars.
function inject_noise!(integrator)
    # The draw at index k is applied at time k * dt.
    step = Int(round(integrator.t / dt))

    if step < 1 || step > length(random_numbers)
        return
    end

    noise_value = random_numbers[step]

    for variable in extrinsic_vars
        integrator.u[x_indices[variable]] += extrinsic_param * noise_value
    end

    push!(noise_log, noise_value)
    push!(time_log, integrator.t)
end

function simulate_sde(params, initial_conditions, T, seed)
    noise_dim = length(f_functions)  # Number of noise terms (propensity functions)
    noise_prototype = zeros(length(initial_conditions), noise_dim)  # Matrix of size (number of states, number of noise terms)
    tspan = (0.0, T)
    sde = SDEProblem(drift!, diffusion!, initial_conditions, tspan, params; noise_rate_prototype = noise_prototype)
    return solve(sde, EM(), dt=dt, saveat=samprate, seed=seed)
end

function simulate_sde_extrinsic(params, initial_conditions, T, seed)
    noise_dim = length(f_functions)  # Number of noise terms (propensity functions)
    noise_prototype = zeros(length(initial_conditions), noise_dim)  # Matrix of size (number of states, number of noise terms)
    tspan = (0.0, T)

    cb_extrinsic = PeriodicCallback(inject_noise!, dt; save_positions = (false, false))

    sde = SDEProblem(drift!, diffusion!, initial_conditions, tspan, params; noise_rate_prototype = noise_prototype)
    return solve(sde, EM(), dt=dt, saveat=samprate, seed=seed, callback=cb_extrinsic)
end

"""
A function to simulate a nonlinear model with nonnegative constraint using Euler-Maruyama.
If a negative state is generated, set the solution to zero.
"""
function simulate_sde_positive(params, initial_conditions, T, seed)
    Random.seed!(seed)

    # Time points at which we want solutions saved
    t_eval = collect(0:samprate:T)
    n_steps = length(t_eval)
    dim = length(initial_conditions)
    num_reactions = length(f_functions)
    
    # Prepare storage for trajectories: size is (n_steps, dim + 1), first column is time
    sol_mat = Matrix{Float64}(undef, n_steps, dim + 1)
    sol_mat[1, 1] = t_eval[1]
    sol_mat[1, 2:end] = initial_conditions
    
    # Pre-allocate arrays to reduce memory allocations in the inner loop
    f_values = Vector{Float64}(undef, num_reactions)
    drift_step = Vector{Float64}(undef, dim)
    diff_step = Vector{Float64}(undef, num_reactions)
    random_nums = Vector{Float64}(undef, num_reactions)
    
    # A helper function to compute a single EM step using pre-allocated arrays
    function em_step!(val, dt_step)
        # Evaluate the propensities at current state
        for i in 1:num_reactions
            f_values[i] = f_functions[i](val, params)
        end
        
        # Generate random numbers once per step
        randn!(random_nums)
        
        # Calculate drift term: S * f_values * dt
        mul!(drift_step, S, f_values)
        drift_step .*= dt_step
        
        # Calculate diffusion term
        for i in 1:num_reactions
            diff_step[i] = sqrt(f_values[i]) * random_nums[i] * sqrt(dt_step) * (1 / sqrt(volume))
        end
        
        # Update val in-place: val += drift_step + S * diff_step
        val .+= drift_step
        val .+= S * diff_step
        return val
    end

    # Main loop over save points
    reject_count = 0
    for i in 2:n_steps
        t_start = t_eval[i-1]
        t_end = t_eval[i]
        current_val = copy(sol_mat[i-1, 2:end])

        # Take steps of size dt between save points
        t_current = t_start
        while t_current < t_end
            # Calculate step size (dt, or remaining time to t_end)
            dt_step = min(dt, t_end - t_current)

            # Update current_val in-place
            em_step!(current_val, dt_step)

            # Check for negativity
            if any(current_val .< 0.0)
                current_val[current_val .< 0.0] .= 0.0
                reject_count += 1
            end

            t_current += dt_step
        end

        # Store the solution at the save point
        sol_mat[i, 1] = t_end
        sol_mat[i, 2:end] = current_val
    end

    return sol_mat, reject_count
end

function simulate_sde_positive_extrinsic(params, initial_conditions, T, seed)
    Random.seed!(seed)

    # Time points at which we want solutions saved
    t_eval = collect(0:samprate:T)
    n_steps = length(t_eval)
    dim = length(initial_conditions)
    num_reactions = length(f_functions)
    
    # Prepare storage for trajectories: size is (n_steps, dim + 1), first column is time
    sol_mat = Matrix{Float64}(undef, n_steps, dim + 1)
    sol_mat[1, 1] = t_eval[1]
    sol_mat[1, 2:end] = initial_conditions
    
    # Pre-allocate arrays to reduce memory allocations in the inner loop
    f_values = Vector{Float64}(undef, num_reactions)
    drift_step = Vector{Float64}(undef, dim)
    diff_step = Vector{Float64}(undef, num_reactions)
    random_nums_intrinsic = Vector{Float64}(undef, num_reactions)

    # Variables for managing extrinsic noise
    L_at_savepoints = Vector{Float64}(undef, n_steps)
    _last_extrinsic_noise_dt_interval = -1

    current_dt_interval_index_for_t0 = Int(floor(t_eval[1] / dt))
    _current_extrinsic_noise_draw = rand(Normal(0, extrinsic_noiseamp))
    _last_extrinsic_noise_dt_interval = current_dt_interval_index_for_t0
    L_at_savepoints[1] = _current_extrinsic_noise_draw

    # Clear logs for tracking noise
    #empty!(noise_log)
    #empty!(time_log)
    
    # A helper function to compute a single EM step using pre-allocated arrays
    function em_step!(val, dt_step)
        # Evaluate the propensities at current state
        for i in 1:num_reactions
            f_values[i] = f_functions[i](val, params)
        end
        
        # Generate random numbers once per step
        randn!(random_nums_intrinsic)
        
        # Calculate drift term: S * f_values * dt
        mul!(drift_step, S, f_values)
        drift_step .*= dt_step
        
        # Calculate diffusion term
        for i in 1:num_reactions
            diff_step[i] = sqrt(f_values[i]) * random_nums_intrinsic[i] * sqrt(dt_step) * (1 / sqrt(volume))
        end
        
        # Update val in-place: val += drift_step + S * diff_step
        val .+= drift_step
        val .+= S * diff_step
        return val
    end

    # Main loop over save points
    reject_count = 0
    for i in 2:n_steps
        t_start = t_eval[i-1]
        t_end = t_eval[i]
        current_val = copy(sol_mat[i-1, 2:end])

        # Carry over the noise draw from the end of the previous save interval initially
        noise_for_this_savepoint = L_at_savepoints[i-1] 
        if i == 2 # For the first interval, ensure it's the one active at t_start (t=0)
            noise_for_this_savepoint = L_at_savepoints[1]
        end

        # Take steps of size dt between save points
        t_current = t_start
        while t_current < t_end
            # Calculate step size (dt, or remaining time to t_end)
            dt_step = min(dt, t_end - t_current)

            # Update current_val in-place
            em_step!(current_val, dt_step)

            # Add extrinsic noise
            current_dt_interval_index = Int(floor(t_current / dt))
            if current_dt_interval_index != _last_extrinsic_noise_dt_interval
                _current_extrinsic_noise_draw = rand(Normal(0, extrinsic_noiseamp))
                _last_extrinsic_noise_dt_interval = current_dt_interval_index
            end
            
            actual_noise_val = extrinsic_param * _current_extrinsic_noise_draw
            for var_name in extrinsic_vars
                idx = x_indices[var_name]
                current_val[idx] += actual_noise_val
            end
            
            # Update the noise to be saved for this t_end point
            noise_for_this_savepoint = _current_extrinsic_noise_draw

            if any(current_val .< 0.0)
                current_val[current_val .< 0.0] .= 0.0
                reject_count += 1
            end
            t_current += dt_step
            
        end

        # Store the solution at the save point
        sol_mat[i, 1] = t_end
        sol_mat[i, 2:end] = current_val
        L_at_savepoints[i] = noise_for_this_savepoint
    end

    return sol_mat, reject_count, L_at_savepoints
end

# Generating random parameters for each simulation
function generate_random_params(model, a, b, seed)
    Random.seed!(seed)
    if model == "massaction"
        rand_nums = exp.(rand(Uniform(log(a), log(b)), 10))
        params = (b1 = round(rand_nums[1], digits=3), b2 = round(rand_nums[2], digits=3),
            b3 = round(rand_nums[3], digits=3), k1 = round(rand_nums[4], digits=3), 
            k2 = round(rand_nums[5], digits=3), d1 = round(rand_nums[6], digits=3), 
            d2 = round(rand_nums[7], digits=3), d3 = round(rand_nums[8], digits=3), 
            d12 = round(rand_nums[9], digits=3), d23 = round(rand_nums[10], digits=3))
        params_df = DataFrame(b1=params.b1, b2=params.b2, b3=params.b3, k1=params.k1, k2=params.k2,
                    d1=params.d1, d2=params.d2, d3=params.d3, d12=params.d12, d23=params.d23)
                                    
    elseif model == "mmrev"
        rand_nums = exp.(rand(Uniform(log(a), log(b)), 13))
        params = (b1 = round(rand_nums[1], digits=3), b2 = round(rand_nums[2], digits=3),
            b3 = round(rand_nums[3], digits=3), Km = round(rand_nums[4], digits=3),
            k1 = round(rand_nums[5], digits=3), k2 = round(rand_nums[6], digits=3), 
            d1 = round(rand_nums[7], digits=3), d2 = round(rand_nums[8], digits=3), 
            d3 = round(rand_nums[9], digits=3), d1p = round(rand_nums[10], digits=3), 
            d3p = round(rand_nums[11], digits=3), p1 = round(rand_nums[12], digits=3), 
            p2 = round(rand_nums[13], digits=3))
        params_df = DataFrame(b1=params.b1, b2=params.b2, b3=params.b3, Km=params.Km, k1=params.k1, 
                                            k2=params.k2, d1=params.d1, d2=params.d2, d3=params.d3, 
                                            d1p=params.d1p, d3p=params.d3p, p1=params.p1, p2=params.p2)
                                        
    elseif model == "mmirrev"
        rand_nums = exp.(rand(Uniform(log(a), log(b)), 13))
        params = (b1 = round(rand_nums[1], digits=3), b2 = round(rand_nums[2], digits=3),
            b3 = round(rand_nums[3], digits=3), Km = round(rand_nums[4], digits=3),
            k1 = round(rand_nums[5], digits=3), k2 = round(rand_nums[6], digits=3), 
            d1 = round(rand_nums[7], digits=3), d2 = round(rand_nums[8], digits=3), 
            d3 = round(rand_nums[9], digits=3), d1p = round(rand_nums[10], digits=3), 
            d3p = round(rand_nums[11], digits=3))
        params_df = DataFrame(b1=params.b1, b2=params.b2, b3=params.b3, Km=params.Km, k1=params.k1, 
                                            k2=params.k2, d1=params.d1, d2=params.d2, d3=params.d3, 
                                            d1p=params.d1p, d3p=params.d3p)
    end
    return params, params_df
end 

parsed_args = parse_commandline()

if !parsed_args["generate_params"] && parsed_args["params"] === nothing
    error("--params is required unless --generate_params=true")
end

# Read in the S matrix
S_df = CSV.read(parsed_args["S"], DataFrame; header=false)
S = Matrix{Int64}(S_df)
#println("S matrix is", S)
# Read in the f vector
f_df = CSV.read(parsed_args["f"], DataFrame; header=false)
f = f_df[:, 1]
f_str = f_df[:, 1] # vector of strings
#println("f vector is", f_str)
# Read in the variable names
x_df = CSV.read(parsed_args["x"], DataFrame; header=false)
x_str = x_df[:, 1]
x_indices = Dict(x_name => idx for (idx, x_name) in enumerate(x_str))
#println("x indices are", x_indices)
# Read parameters from CSV
if !parsed_args["generate_params"]
    params_df = CSV.read(parsed_args["params"], DataFrame, types=Float64)
    params = Dict(name => params_df[1, name] for name in names(params_df))
else
    # Generate random parameters
    a = 0.1
    b = 10.0
    seed = parsed_args["exp"]  # Use the provided random seed
    params_tuple, params_df = generate_random_params(parsed_args["modelname"], a, b, seed)
    params = Dict(name => params_df[1, name] for name in names(params_df))
end

# Read in the other options
vol_string, volume = parse_volume(parsed_args["vol"])
rand_seed = parsed_args["seed"]
experiment = parsed_args["exp"]
model = parsed_args["modelname"]
output_path = String(rstrip(parsed_args["output"], '/'))  # a trailing '/' would put parameters.csv in the wrong directory
samprate = parsed_args["samprate"]
dt = parsed_args["solveat"]
M = parsed_args["M"]
steady_state_path = parsed_args["steady_state"]
initial_conditions_path = parsed_args["initial_conditions"]
# Define the maximum time for the simulation
T = samprate * M

# Parse the extrinsic noise option
if parsed_args["extrinsic_noise"] !== nothing
    #println("defining extrinsic noise")
    extrinsic_noise = true
    extrinsic_list = split(parsed_args["extrinsic_noise"], ",")
    extrinsic_vars = extrinsic_list[1:2]
    extrinsic_noiseamp = parse(Float64, extrinsic_list[3])
    global extrinsic_param = parse(Float64, extrinsic_list[4])

    if !parsed_args["nonnegative"]
        N_rand = Int(ceil(T / dt)) + 1
        random_numbers = rand(Normal(0, extrinsic_noiseamp), N_rand)
        noise_log = Float64[]
        time_log  = Float64[]
    end
else
    extrinsic_noise = nothing
end

# Parse the propensity functions
f_functions = parse_propensity_functions(f_str, x_indices, params)
#println("Parsed propensity functions: ", f_functions)
# Select the drift and diffusion functions
drift!, diffusion! = select_model_functions(parsed_args["linearised"])

# Get the steady state; read from steady_state_path if provided, otherwise compute
if steady_state_path !== nothing
    ss_df = CSV.read(steady_state_path, DataFrame, header=false)
    steady_state = ss_df[!, 1]
else
    steady_state = find_steady_state(params)
    if steady_state === nothing
        error("Steady state could not be found. Simulation aborted.")
    end
end

ss_df = steady_state_df(steady_state)

# Initial conditions
if parsed_args["linearised"]
    # Compute linearisation terms (always needed for linear model)
    epsilon = 1 / volume
    steady_f_values = [f(steady_state, params) for f in f_functions]
    diag_f = Diagonal(steady_f_values)
    cov_mat = epsilon * S * diag_f * S'
    variances = diag(cov_mat)
    variances = map(x -> x ≥ 0 ? x : 0.0, variances)
    # Global variables for linear model
    global J = ForwardDiff.jacobian(Sf, steady_state)
    global sqrt_f_values = sqrt.(abs.(steady_f_values))
    # Use provided initial conditions if supplied; otherwise sample Gaussian
    if initial_conditions_path !== nothing
        ic_df = CSV.read(initial_conditions_path, DataFrame; header=false)
        x0 = Float64.(Vector(ic_df[!, 1]))
    else
        x0 = [rand(Normal(0, sqrt(v))) for v in variances]
    end
    lin = "linear"
else
    # Nonlinear: use provided initial conditions if supplied; otherwise use steady state
    if initial_conditions_path !== nothing
        ic_df = CSV.read(initial_conditions_path, DataFrame; header=false)
        x0 = Float64.(Vector(ic_df[!, 1]))
    else
        x0 = steady_state
    end
    lin = "nonlinear"
end

#output_path = string(exp_path, "/", rand_seed)
if !isdir(output_path)
    mkpath(output_path)
end

idx_seed = findlast(==('/'), output_path)
exp_path = output_path[1:idx_seed-1]

CSV.write(string(exp_path, "/steady_state.csv"), ss_df) 
CSV.write(string(exp_path, "/parameters.csv"), params_df)

# Simulate the SDE
try
    if extrinsic_noise === nothing
        if !parsed_args["linearised"] && parsed_args["nonnegative"]
            println("Simulating nonlinear model with nonnegative constraint.")
            sol_mat, reject_count = simulate_sde_positive(params, x0, T, rand_seed)
            println("Simulation complete with", string(reject_count), "rejections.")

            columns = ["timestamp", x_str...]
            sol_df = DataFrame(sol_mat, columns)

            CSV.write(string(output_path, "/reject_count_", experiment, ".csv"), DataFrame(reject_count = reject_count))

        else
            sol = simulate_sde(params, x0, T, rand_seed)
            println("Simulation complete.")
            sol_df = DataFrame(sol)

        end

        CSV.write(string(output_path, "/trajectory_", experiment, ".csv"), sol_df)
        println("simulation complete and trajectory saved to ", string(output_path, "/trajectory_", experiment, ".csv"))

    else # Extrinsic noise option active
        if !parsed_args["linearised"] && parsed_args["nonnegative"]
            println("Simulating nonlinear model with nonnegative constraint and extrinsic noise.")
            sol_mat, reject_count, L_values_at_savepoints = simulate_sde_positive_extrinsic(params, x0, T, rand_seed)
            println("Simulation complete with", string(reject_count), "rejections.")

            columns = ["timestamp", x_str...]
            sol_df = DataFrame(sol_mat, columns)
            sol_df[!, :L] = L_values_at_savepoints

            CSV.write(string(output_path, "/reject_count_", experiment, ".csv"), DataFrame(reject_count = reject_count))
            CSV.write(string(output_path, "/trajectory_", experiment, ".csv"), sol_df)

        else
            sol = simulate_sde_extrinsic(params, x0, T, rand_seed)
            sol_df = DataFrame(sol)

            # Append random_numbers to the DataFrame as column "L" 
            noise_df = DataFrame(timestamp = time_log, L = noise_log)
            noise_df.timestamp .= round.(noise_df.timestamp, digits=10)
            sol_df.timestamp .= round.(sol_df.timestamp, digits=10)
            merged_df = sort(leftjoin(sol_df, noise_df, on=:timestamp), :timestamp)
            merged_df[!, :L] .= coalesce.(merged_df[!, :L], 0.0) # set missing values at start and end to 0

            CSV.write(string(output_path, "/trajectory_", experiment, ".csv"), merged_df)
        end
        println("simulation complete and trajectory saved to ", string(output_path, "/trajectory_", experiment, ".csv"))

    end

catch e
    showerror(stderr, e, catch_backtrace())
    println()
    rethrow()
end