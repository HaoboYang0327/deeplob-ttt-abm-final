function valid_lob_frame(; levels::Int64=3)
    lob = DataFrame(
        snapshot_index=[1],
        snapshot_time=[1],
        best_bid=[99.0],
        best_ask=[101.0],
        mid_price=[100.0],
    )
    for level in 1:levels
        lob[!, Symbol("ask_$(level)_price")] = [level <= 2 ? 100.0 + level : NaN]
        lob[!, Symbol("ask_$(level)_size")] = [level <= 2 ? 10 - level : 0]
        lob[!, Symbol("bid_$(level)_price")] = [level <= 2 ? 100.0 - level : NaN]
        lob[!, Symbol("bid_$(level)_size")] = [level <= 2 ? 10 - level : 0]
    end
    return lob
end

@testset verbose=true "pilot dataset validation" begin
    @testset "valid row passes" begin
        lob = valid_lob_frame()
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test isempty(result.failures)
        @test result.valid_rows == [true]
        @test result.final_valid_mid == 100.0
    end

    @testset "rule 1 catches crossed top of book" begin
        lob = valid_lob_frame()
        lob.best_bid[1] = 101.0
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test "rule_1_best_bid_not_less_than_best_ask" in result.failures.violated_rule
    end

    @testset "rule 2 catches non-decreasing bid levels" begin
        lob = valid_lob_frame()
        lob.bid_2_price[1] = 99.0
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test "rule_2_bid_levels_not_strictly_decreasing" in result.failures.violated_rule
    end

    @testset "rule 3 catches non-increasing ask levels" begin
        lob = valid_lob_frame()
        lob.ask_2_price[1] = 101.0
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test "rule_3_ask_levels_not_strictly_increasing" in result.failures.violated_rule
    end

    @testset "rule 4 catches non-positive non-empty sizes" begin
        lob = valid_lob_frame()
        lob.ask_1_size[1] = 0
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test "rule_4_non_positive_size" in result.failures.violated_rule
    end

    @testset "rule 5 catches gaps followed by deeper levels" begin
        lob = valid_lob_frame()
        lob.ask_2_price[1] = NaN
        lob.ask_2_size[1] = 0
        lob.ask_3_price[1] = 103.0
        lob.ask_3_size[1] = 7
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test "rule_5_non_contiguous_levels" in result.failures.violated_rule
    end

    @testset "rule 6 catches inconsistent price and size pairs" begin
        lob = valid_lob_frame()
        lob.bid_2_price[1] = NaN
        lob.bid_2_size[1] = 5
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test "rule_6_price_missing_with_size_present" in result.failures.violated_rule

        lob = valid_lob_frame()
        lob.bid_2_size[1] = 0
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test "rule_6_price_present_with_non_positive_size" in result.failures.violated_rule
    end

    @testset "final valid mid falls back to last valid row" begin
        lob = vcat(valid_lob_frame(), valid_lob_frame())
        lob.snapshot_index .= [1, 2]
        lob.snapshot_time .= [1, 2]
        lob.best_bid[2] = 102.0
        lob.best_ask[2] = 101.0
        lob.mid_price[2] = NaN
        result = validate_lob(lob; split="test_r0", episode_id="episode_000", seed=1, levels=3)
        @test result.final_valid_mid == 100.0
    end
end

@testset verbose=true "pilot dataset stylized facts" begin
    @testset "event-time log returns are computed from positive mids" begin
        mids = [100.0, 101.0, NaN, 103.0]
        returns = compute_event_time_log_returns(mids)
        expected = diff(log.([100.0, 101.0, 103.0]))
        @test isapprox(returns, expected)
    end

    @testset "noise trader limit center weakly anchors to fundamentals" begin
        agent = NoiseTrader(1, 1.0, 1.0, 1.0, 0.0, 1, 0.0)
        params = Dict(
            "fundamental_price" => 90.0,
            "fundamental_dynamics" => fill(75.0, 10),
            "noise_anchor_weight" => 0.2,
        )
        simulation = Dict("current_time" => 1)

        anchored_book = Book(
            Dict{Float64, OrderedSet{LimitOrder}}(),
            Dict{Float64, OrderedSet{LimitOrder}}(),
            99.0,
            101.0,
            "ABC",
            0.5,
        )
        @test noise_limit_order_center(agent, anchored_book, params, simulation) == 98.0

        empty_book = Book(
            Dict{Float64, OrderedSet{LimitOrder}}(),
            Dict{Float64, OrderedSet{LimitOrder}}(),
            NaN,
            NaN,
            "ABC",
            0.5,
        )
        @test noise_limit_order_center(agent, empty_book, params, simulation) == 90.0
    end

    @testset "noise trader uses current mid when anchor weight is omitted" begin
        agent = NoiseTrader(1, 1.0, 1.0, 1.0, 0.0, 1, 0.0)
        params = Dict(
            "fundamental_price" => 90.0,
            "fundamental_dynamics" => fill(75.0, 10),
        )
        simulation = Dict("current_time" => 1)
        anchored_book = Book(
            Dict{Float64, OrderedSet{LimitOrder}}(),
            Dict{Float64, OrderedSet{LimitOrder}}(),
            99.0,
            101.0,
            "ABC",
            0.5,
        )
        @test noise_limit_order_center(agent, anchored_book, params, simulation) == 100.0
    end

    @testset "return evaluation passes on clustered volatility" begin
        import Random

        Random.seed!(42)
        n = 50000
        sigma = zeros(Float64, n)
        sigma[1] = 1.0
        for i in 2:n
            sigma[i] = exp(0.995 * log(sigma[i - 1]) + 0.12 * randn())
        end
        signs = ifelse.(rand(n) .> 0.5, 1.0, -1.0)
        returns = sigma .* signs
        returns .-= mean(returns)

        result = evaluate_return_series(returns)
        @test result.n_returns == n
        @test result.excess_kurtosis > 0
        @test result.raw_acf_maxabs_1_10 <= 0.1
        @test result.abs_acf_lag1 > 0
        @test result.abs_acf_mean_1_10 > 0.05
        @test result.stylized_facts_passed
    end

    @testset "return evaluation fails on degenerate series" begin
        result = evaluate_return_series(zeros(50))
        @test !result.stylized_facts_passed
        @test result.n_returns == 50
    end
end

@testset verbose=true "pilot dataset parquet io" begin
    temp_dir = mktempdir()
    path = joinpath(temp_dir, "sample.parquet")
    frame = DataFrame(name=["episode_000"], value=[1.5])
    Parquet2.writefile(path, frame)
    reloaded = DataFrame(Parquet2.readfile(path))

    @test names(reloaded) == names(frame)
    @test reloaded.name == frame.name
    @test reloaded.value == frame.value
end
