using ArgParse
using DataFrames
using Parquet2

import Random

include("../src/orders.jl")
include("../src/books.jl")
include("../src/market_state.jl")
include("../src/agents/budget.jl")
include("../src/agents.jl")
include("../src/saving_data.jl")
include("../src/handling_order.jl")
include("../src/changing_order.jl")
include("../src/simulation.jl")
include("../src/validation.jl")
include("../src/stylized_facts.jl")
include("configs/simple_abm_params.jl")

function parse_commandline()
    settings = ArgParseSettings()
    @add_arg_table settings begin
        "--dataset"
            help = "dataset split to generate: all, tests, Train_r0, Val_r0, test_r0, test_r1, test_r2, test_r3"
            arg_type = String
            default = "all"
        "--results_dir"
            help = "directory to save results"
            arg_type = String
            default = "results"
        "--tick_size"
            help = "price tick size"
            arg_type = Float64
            default = 0.01
        "--levels"
            help = "number of LOB levels to save"
            arg_type = Int64
            default = 10
        "--end_time"
            help = "simulation length"
            arg_type = Int64
            default = 360000
        "--episodes"
            help = "number of episodes per split"
            arg_type = Int64
            default = 10
    end
    return parse_args(settings)
end

function empty_events_dataframe()
    return DataFrame(
        time=Int64[],
        type=Int64[],
        order_id=Int64[],
        size=Int64[],
        price=Float64[],
        direction=Int64[],
        agent_id=Int64[],
        cross_order=Int64[],
        cross_agent=Int64[],
    )
end

function events_dataframe(events::Vector{Event})
    if isempty(events)
        return empty_events_dataframe()
    end
    return DataFrame(
        time=[event.time for event in events],
        type=[event.type for event in events],
        order_id=[event.order_id for event in events],
        size=[event.size for event in events],
        price=[Float64(event.price) for event in events],
        direction=[event.direction for event in events],
        agent_id=[event.agent_id for event in events],
        cross_order=[event.cross_order for event in events],
        cross_agent=[event.cross_agent for event in events],
    )
end

function empty_lob_dataframe(levels::Int64)
    frame = DataFrame(
        snapshot_index=Int64[],
        snapshot_time=Int64[],
        best_bid=Float64[],
        best_ask=Float64[],
        mid_price=Float64[],
    )
    for level in 1:levels
        frame[!, Symbol("ask_$(level)_price")] = Float64[]
        frame[!, Symbol("ask_$(level)_size")] = Int64[]
        frame[!, Symbol("bid_$(level)_price")] = Float64[]
        frame[!, Symbol("bid_$(level)_size")] = Int64[]
    end
    return frame
end

function snapshots_dataframe(simulation::Dict, levels::Int64)
    snapshots = simulation["snapshots"]
    snapshot_times = simulation["snapshot_times"]
    if isempty(snapshots)
        return empty_lob_dataframe(levels)
    end

    frame = DataFrame(
        snapshot_index=collect(1:length(snapshots)),
        snapshot_time=Int64.(snapshot_times),
        best_bid=fill(NaN, length(snapshots)),
        best_ask=fill(NaN, length(snapshots)),
        mid_price=fill(NaN, length(snapshots)),
    )
    for level in 1:levels
        frame[!, Symbol("ask_$(level)_price")] = fill(NaN, length(snapshots))
        frame[!, Symbol("ask_$(level)_size")] = zeros(Int64, length(snapshots))
        frame[!, Symbol("bid_$(level)_price")] = fill(NaN, length(snapshots))
        frame[!, Symbol("bid_$(level)_size")] = zeros(Int64, length(snapshots))
    end

    for (index, snapshot) in enumerate(snapshots)
        frame.best_ask[index] = snapshot.ask_prices[1]
        frame.best_bid[index] = snapshot.bid_prices[1]
        if isfinite(frame.best_ask[index]) && isfinite(frame.best_bid[index])
            frame.mid_price[index] = (frame.best_ask[index] + frame.best_bid[index]) / 2.0
        end

        for level in 1:levels
            frame[index, Symbol("ask_$(level)_price")] = snapshot.ask_prices[level]
            frame[index, Symbol("ask_$(level)_size")] = Int64(snapshot.ask_volumes[level])
            frame[index, Symbol("bid_$(level)_price")] = snapshot.bid_prices[level]
            frame[index, Symbol("bid_$(level)_size")] = Int64(snapshot.bid_volumes[level])
        end
    end

    return frame
end

function write_parquet_table(path::String, table)
    mkpath(dirname(path))
    Parquet2.writefile(path, table)
end

function build_fundamental_dynamics(initial_mid::Float64, end_time::Int64)
    dynamics = fill(initial_mid, end_time)
    dynamics[Int(end_time / 4):end] .= 0.7 * initial_mid
    dynamics[Int(end_time / 2):end] .= 1.0 * initial_mid
    dynamics[Int(3 * end_time / 4):end] .= 0.7 * initial_mid
    return dynamics
end

function build_params(args, initial_mid::Float64)
    params = Dict{String, Any}()
    params["end_time"] = args["end_time"]
    params["snapshots"] = true
    params["levels"] = args["levels"]
    params["save_events"] = true
    params["tick_size"] = args["tick_size"]
    params["initial_time"] = 1
    params["fundamental_price"] = initial_mid
    params["fundamental_dynamics"] = build_fundamental_dynamics(initial_mid, params["end_time"])
    params["init_volume"] = 100
    params["init_book_sigma"] = 4.0
    return params
end

function zero_agent_counts()
    return Dict(name => 0 for name in agents_names)
end

function build_split_specs()
    tuned_market_taker_params = Dict(
        "MarketTaker(1)" => (8e5, 15000, 3e3, 12, 3, 0.6),
        "MarketTaker(2)" => (1.2e6, 12000, 2.5e3, 20, 4, 0.8),
        "MarketTaker(3)" => (6e5, 18000, 3.5e3, 8, 2, 0.5),
    )
    r2_market_maker_params = Dict(
        "MarketMaker(1)" => (4e5, 3, 0.8, 3),
        "MarketMaker(2)" => (2e6, 5, 1.2, 3),
        "MarketMaker(3)" => (1.2e6, 7, 1.0, 3),
    )
    r3_market_maker_params = Dict(
        "MarketMaker(1)" => (4.0e5, 5, 0.6, 5),
        "MarketMaker(2)" => (2.0e6, 8, 0.8, 5),
        "MarketMaker(3)" => (1.3e6, 10, 0.7, 5),
    )
    r2_chartist_params = Dict(
        "Chartist(1)" => (7e4, 1.2e5, 0.95, 0.12, 900, 6, 1.4),
        "Chartist(2)" => (1.0e5, 1.6e5, 0.55, 0.10, 1800, 5, 1.2),
        "Chartist(3)" => (1.4e5, 2.0e5, -0.25, 0.08, 1200, 3, 1.0),
        "Chartist(4)" => (1.8e5, 2.8e5, -0.15, 0.07, 2500, 2, 0.8),
    )
    r2_fundamentalist_params = Dict(
        "Fundamentalist(1)" => (1.5e5, 2.5e5, 0.35, 0.06, 4000, 3, 0.9),
        "Fundamentalist(2)" => (2.0e5, 3.2e5, 0.25, 0.05, 6500, 2, 0.8),
        "Fundamentalist(3)" => (2.6e5, 4.2e5, 0.18, 0.04, 9000, 2, 0.7),
        "Fundamentalist(4)" => (1.8e5, 3.0e5, 0.28, 0.05, 5000, 3, 0.8),
    )
    r3_chartist_params = Dict(
        "Chartist(1)" => (1.8e5, 3.0e5, 0.24, 0.05, 3200, 2, 0.7),
        "Chartist(2)" => (2.4e5, 3.8e5, 0.14, 0.045, 5400, 2, 0.6),
        "Chartist(3)" => (1.8e5, 3.0e5, -0.24, 0.05, 3200, 2, 0.7),
        "Chartist(4)" => (2.4e5, 3.8e5, -0.14, 0.045, 5400, 2, 0.6),
    )
    r3_fundamentalist_params = Dict(
        "Fundamentalist(1)" => (1.2e5, 1.8e5, 0.55, 0.08, 4500, 4, 1.0),
        "Fundamentalist(2)" => (1.6e5, 2.3e5, 0.38, 0.07, 6500, 4, 0.9),
        "Fundamentalist(3)" => (2.0e5, 2.9e5, 0.25, 0.06, 9000, 3, 0.8),
        "Fundamentalist(4)" => (1.3e5, 2.0e5, 0.45, 0.08, 5000, 4, 1.0),
    )
    tuned_test_noise = (8e5, 1.8e6, 6e6, 0.7, 4, 1.0)
    r2_test_noise = (1.1e6, 1.2e6, 6.5e6, 0.9, 4, 1.1)
    r3_test_noise = (8.5e5, 1.7e6, 6.0e6, 0.85, 4, 1.0)
    train_noise = (6e5, 1.4e6, 5.5e6, 0.9, 5, 1.2)
    val_noise = (9e5, 1.9e6, 6.5e6, 0.75, 4, 1.0)

    r0_counts = zero_agent_counts()
    r0_counts["MarketMaker(1)"] = 2
    r0_counts["MarketMaker(2)"] = 2
    r0_counts["MarketMaker(3)"] = 2
    r0_counts["MarketTaker(1)"] = 10
    r0_counts["MarketTaker(2)"] = 10
    r0_counts["MarketTaker(3)"] = 10
    r0_counts["NoiseTrader(1)"] = 1060

    r1_counts = copy(r0_counts)
    r1_counts["MarketMaker(1)"] = 20
    r1_counts["MarketMaker(2)"] = 20
    r1_counts["MarketMaker(3)"] = 20

    test_r1_counts = copy(r0_counts)
    test_r1_counts["MarketMaker(1)"] = 12
    test_r1_counts["MarketMaker(2)"] = 12
    test_r1_counts["MarketMaker(3)"] = 12
    test_r1_counts["Chartist(1)"] = 60
    test_r1_counts["Chartist(2)"] = 60
    test_r1_counts["Chartist(3)"] = 60
    test_r1_counts["Chartist(4)"] = 60

    r2_counts = copy(r1_counts)
    r2_counts["Chartist(1)"] = 280
    r2_counts["Chartist(2)"] = 280
    r2_counts["Chartist(3)"] = 60
    r2_counts["Chartist(4)"] = 60
    r2_counts["Fundamentalist(1)"] = 40
    r2_counts["Fundamentalist(2)"] = 40
    r2_counts["Fundamentalist(3)"] = 40
    r2_counts["Fundamentalist(4)"] = 40

    r3_counts = copy(r1_counts)
    r3_counts["Chartist(1)"] = 100
    r3_counts["Chartist(2)"] = 100
    r3_counts["Chartist(3)"] = 100
    r3_counts["Chartist(4)"] = 100
    r3_counts["Fundamentalist(1)"] = 90
    r3_counts["Fundamentalist(2)"] = 90
    r3_counts["Fundamentalist(3)"] = 90
    r3_counts["Fundamentalist(4)"] = 90

    return [
        (
            name="Train_r0",
            counts=copy(r0_counts),
            noise_profile=train_noise,
            mechanism_stack="NoiseTrader(1) + MarketTaker(1..3) + MarketMaker(1..3)",
            initial_mid=100.0,
            seed_start=1001,
            agent_param_overrides=tuned_market_taker_params,
            noise_anchor_weight=0.1,
        ),
        (
            name="Val_r0",
            counts=copy(r0_counts),
            noise_profile=val_noise,
            mechanism_stack="NoiseTrader(1) + MarketTaker(1..3) + MarketMaker(1..3)",
            initial_mid=100.0,
            seed_start=2001,
            agent_param_overrides=tuned_market_taker_params,
            noise_anchor_weight=0.2,
        ),
        (
            name="test_r0",
            counts=copy(r1_counts),
            noise_profile=tuned_test_noise,
            mechanism_stack="NoiseTrader(1) + MarketTaker(1..3) + MarketMaker(1..3)",
            initial_mid=100.0,
            seed_start=101,
            agent_param_overrides=tuned_market_taker_params,
            noise_anchor_weight=0.0,
        ),
        (
            name="test_r1",
            counts=copy(test_r1_counts),
            noise_profile=tuned_test_noise,
            mechanism_stack="sparse-book regime + boosted MarketMaker + Chartist(1..4)",
            initial_mid=100.0,
            seed_start=1,
            agent_param_overrides=merge(
                tuned_market_taker_params,
                r3_market_maker_params,
                r3_chartist_params,
            ),
            noise_anchor_weight=0.2,
        ),
        (
            name="test_r2",
            counts=copy(r2_counts),
            noise_profile=r2_test_noise,
            mechanism_stack="test_r0 + Chartist(1..4) + Fundamentalist(1..4)",
            initial_mid=100.0,
            seed_start=201,
            agent_param_overrides=merge(
                tuned_market_taker_params,
                r2_market_maker_params,
                r2_chartist_params,
                r2_fundamentalist_params,
            ),
            noise_anchor_weight=0.05,
        ),
        (
            name="test_r3",
            counts=copy(r3_counts),
            noise_profile=r3_test_noise,
            mechanism_stack="test_r0 + Chartist(1..4) + Fundamentalist(1..4)",
            initial_mid=100.0,
            seed_start=301,
            agent_param_overrides=merge(
                tuned_market_taker_params,
                r3_market_maker_params,
                r3_chartist_params,
                r3_fundamentalist_params,
            ),
            noise_anchor_weight=0.2,
        ),
    ]
end

function select_split_specs(all_specs, dataset_name::String)
    if dataset_name == "all"
        return all_specs
    elseif dataset_name == "tests"
        return filter(spec -> startswith(spec.name, "test_"), all_specs)
    end
    selected = filter(spec -> spec.name == dataset_name, all_specs)
    if isempty(selected)
        available = join([spec.name for spec in all_specs], ", ")
        throw(ArgumentError("Unknown dataset $(dataset_name). Available: $(available), all, tests"))
    end
    return selected
end

function build_agent_params(noise_profile, agent_param_overrides)
    split_agent_params = copy(agents_params)
    split_agent_params["NoiseTrader(1)"] = noise_profile
    for (name, params) in agent_param_overrides
        split_agent_params[name] = params
    end
    return split_agent_params
end

function build_agent_counts_vector(count_map::Dict{String, Int64})
    return Int64[get(count_map, name, 0) for name in agents_names]
end

function agent_family(name::String)
    if startswith(name, "NoiseTrader")
        return "NoiseTrader"
    elseif startswith(name, "MarketMaker")
        return "MarketMaker"
    elseif startswith(name, "MarketTaker")
        return "MarketTaker"
    elseif startswith(name, "Fundamentalist")
        return "Fundamentalist"
    elseif startswith(name, "Chartist")
        return "Chartist"
    end
    return "Other"
end

function build_agent_family_map(count_map::Dict{String, Int64})
    family_map = Dict{Int64, String}()
    next_id = 1
    for name in agents_names
        count = get(count_map, name, 0)
        family = agent_family(name)
        for agent_id in next_id:(next_id + count - 1)
            family_map[agent_id] = family
        end
        next_id += count
    end
    return family_map
end

function active_message_counts(order_messages::DataFrame, count_map::Dict{String, Int64})
    family_map = build_agent_family_map(count_map)
    counts = Dict(
        "NoiseTrader" => 0,
        "MarketMaker" => 0,
        "MarketTaker" => 0,
        "Fundamentalist" => 0,
        "Chartist" => 0,
    )
    for row in eachrow(order_messages)
        if row.type == 4
            continue
        end
        family = get(family_map, Int64(row.agent_id), "Other")
        if haskey(counts, family)
            counts[family] += 1
        end
    end
    return (
        active_noise_messages=Int64(counts["NoiseTrader"]),
        active_market_maker_messages=Int64(counts["MarketMaker"]),
        active_market_taker_messages=Int64(counts["MarketTaker"]),
        active_fundamentalist_messages=Int64(counts["Fundamentalist"]),
        active_chartist_messages=Int64(counts["Chartist"]),
    )
end

function stylized_failure_flags(stylized)
    raw_corr_passed = isfinite(stylized.raw_acf_maxabs_1_10) && (stylized.raw_acf_maxabs_1_10 <= 0.1)
    abs_corr_passed = isfinite(stylized.abs_acf_lag1) &&
                      isfinite(stylized.abs_acf_mean_1_10) &&
                      (stylized.abs_acf_lag1 > 0) &&
                      (stylized.abs_acf_mean_1_10 > 0.05)
    return (
        fail_raw_corr=!raw_corr_passed,
        fail_abs_corr=!abs_corr_passed,
    )
end

function empty_stylized_report()
    return DataFrame(
        split=String[],
        episode_id=String[],
        seed=Int64[],
        initial_mid=Float64[],
        final_valid_mid=Float64[],
        n_returns=Int64[],
        mean_return=Float64[],
        std_return=Float64[],
        excess_kurtosis=Float64[],
        raw_acf_lag1=Float64[],
        raw_acf_maxabs_1_10=Float64[],
        abs_acf_lag1=Float64[],
        abs_acf_mean_1_10=Float64[],
        fail_raw_corr=Bool[],
        fail_abs_corr=Bool[],
        active_noise_messages=Int64[],
        active_market_maker_messages=Int64[],
        active_market_taker_messages=Int64[],
        active_fundamentalist_messages=Int64[],
        active_chartist_messages=Int64[],
        stylized_facts_passed=Bool[],
    )
end

function empty_manifest()
    return DataFrame(
        split=String[],
        episode_id=String[],
        seed=Int64[],
        initial_mid=Float64[],
        final_valid_mid=Float64[],
        mechanism_stack=String[],
        noise_profile=String[],
        validation_passed=Bool[],
        fail_raw_corr=Bool[],
        fail_abs_corr=Bool[],
        active_noise_messages=Int64[],
        active_market_maker_messages=Int64[],
        active_market_taker_messages=Int64[],
        active_fundamentalist_messages=Int64[],
        active_chartist_messages=Int64[],
        stylized_facts_passed=Bool[],
    )
end

function episode_label(index::Int64)
    return "episode_" * lpad(string(index), 3, '0')
end

function run_split_episode(split_spec, args, episode_id::String, seed::Int64, initial_mid::Float64)
    split_name = split_spec.name
    params = build_params(args, initial_mid)
    params["noise_anchor_weight"] = split_spec.noise_anchor_weight
    split_agent_params = build_agent_params(split_spec.noise_profile, split_spec.agent_param_overrides)
    agent_counts = build_agent_counts_vector(split_spec.counts)
    agents = initiate_agents(split_agent_params, agent_counts, agents_names)

    Random.seed!(seed)
    book = Book(
        Dict{Float64, OrderedSet{LimitOrder}}(),
        Dict{Float64, OrderedSet{LimitOrder}}(),
        NaN,
        NaN,
        "ABC",
        params["tick_size"],
    )

    fill_book!(book, agents, agent_counts, params)
    params["first_id"] = params["init_volume"] + 1

    simulation_outcome = run_simulation(agents, book, PriorityQueue(), params)
    order_messages = events_dataframe(simulation_outcome["events"])
    lob = snapshots_dataframe(simulation_outcome, params["levels"])
    validation = validate_lob(
        lob;
        split=split_name,
        episode_id=episode_id,
        seed=seed,
        levels=params["levels"],
    )

    if nrow(validation.failures) > 0
        return (
            success=false,
            split_name=split_name,
            episode_id=episode_id,
            failures=validation.failures,
        )
    end

    stylized = evaluate_stylized_facts(lob.mid_price[validation.valid_rows])
    failure_flags = stylized_failure_flags(stylized)
    message_counts = active_message_counts(order_messages, split_spec.counts)
    episode_dir = joinpath(args["results_dir"], split_name, episode_id)
    write_parquet_table(joinpath(episode_dir, "order_messages.parquet"), order_messages)
    write_parquet_table(joinpath(episode_dir, "lob.parquet"), lob)

    episode_meta = DataFrame(
        split=[split_name],
        episode_id=[episode_id],
        seed=[Int64(seed)],
        initial_mid=[Float64(initial_mid)],
        final_valid_mid=[Float64(validation.final_valid_mid)],
        mechanism_stack=[split_spec.mechanism_stack],
        noise_profile=[repr(split_spec.noise_profile)],
        validation_passed=[true],
        fail_raw_corr=[Bool(failure_flags.fail_raw_corr)],
        fail_abs_corr=[Bool(failure_flags.fail_abs_corr)],
        active_noise_messages=[Int64(message_counts.active_noise_messages)],
        active_market_maker_messages=[Int64(message_counts.active_market_maker_messages)],
        active_market_taker_messages=[Int64(message_counts.active_market_taker_messages)],
        active_fundamentalist_messages=[Int64(message_counts.active_fundamentalist_messages)],
        active_chartist_messages=[Int64(message_counts.active_chartist_messages)],
        stylized_facts_passed=[Bool(stylized.stylized_facts_passed)],
    )
    write_parquet_table(joinpath(episode_dir, "episode_meta.parquet"), episode_meta)

    stylized_row = (
        split=split_name,
        episode_id=episode_id,
        seed=Int64(seed),
        initial_mid=Float64(initial_mid),
        final_valid_mid=Float64(validation.final_valid_mid),
        n_returns=Int64(stylized.n_returns),
        mean_return=Float64(stylized.mean_return),
        std_return=Float64(stylized.std_return),
        excess_kurtosis=Float64(stylized.excess_kurtosis),
        raw_acf_lag1=Float64(stylized.raw_acf_lag1),
        raw_acf_maxabs_1_10=Float64(stylized.raw_acf_maxabs_1_10),
        abs_acf_lag1=Float64(stylized.abs_acf_lag1),
        abs_acf_mean_1_10=Float64(stylized.abs_acf_mean_1_10),
        fail_raw_corr=Bool(failure_flags.fail_raw_corr),
        fail_abs_corr=Bool(failure_flags.fail_abs_corr),
        active_noise_messages=Int64(message_counts.active_noise_messages),
        active_market_maker_messages=Int64(message_counts.active_market_maker_messages),
        active_market_taker_messages=Int64(message_counts.active_market_taker_messages),
        active_fundamentalist_messages=Int64(message_counts.active_fundamentalist_messages),
        active_chartist_messages=Int64(message_counts.active_chartist_messages),
        stylized_facts_passed=Bool(stylized.stylized_facts_passed),
    )

    return (
        success=true,
        split_name=split_name,
        episode_id=episode_id,
        episode_meta=episode_meta,
        stylized_row=stylized_row,
        final_valid_mid=Float64(validation.final_valid_mid),
    )
end

function run_split(split_spec, args)
    split_dir = joinpath(args["results_dir"], split_spec.name)
    if isdir(split_dir)
        rm(split_dir; recursive=true, force=true)
    end

    manifest = empty_manifest()
    stylized_rows = NamedTuple[]
    current_initial_mid = Float64(split_spec.initial_mid)

    for episode_index in 0:(args["episodes"] - 1)
        episode_id = episode_label(episode_index)
        seed = split_spec.seed_start + episode_index
        println("Generating $(split_spec.name)/$(episode_id)")
        result = run_split_episode(split_spec, args, episode_id, seed, current_initial_mid)
        if !result.success
            return result
        end

        append!(manifest, result.episode_meta)
        push!(stylized_rows, result.stylized_row)
        current_initial_mid = result.final_valid_mid
    end

    write_parquet_table(joinpath(split_dir, "manifest.parquet"), manifest)
    return (
        success=true,
        split_name=split_spec.name,
        stylized_rows=stylized_rows,
    )
end

function main()
    args = parse_commandline()
    mkpath(args["results_dir"])

    validation_report_path = joinpath(args["results_dir"], "validation_failure_report.parquet")
    stylized_report_path = joinpath(args["results_dir"], "stylized_facts_report.parquet")
    if isfile(validation_report_path)
        rm(validation_report_path)
    end
    if isfile(stylized_report_path)
        rm(stylized_report_path)
    end

    split_specs = select_split_specs(build_split_specs(), args["dataset"])
    stylized_rows = NamedTuple[]

    for split_spec in split_specs
        result = run_split(split_spec, args)
        if !result.success
            write_parquet_table(validation_report_path, result.failures)
            error("Structural validation failed for $(result.split_name)/$(result.episode_id).")
        end
        append!(stylized_rows, result.stylized_rows)
    end

    write_parquet_table(validation_report_path, empty_validation_failure_report())
    write_parquet_table(stylized_report_path, DataFrame(stylized_rows))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
