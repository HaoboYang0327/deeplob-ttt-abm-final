using Statistics

function compute_event_time_log_returns(mid_prices::AbstractVector{<:Real})
    valid_mids = Float64[]
    for mid in mid_prices
        if isfinite(mid) && mid > 0
            push!(valid_mids, Float64(mid))
        end
    end
    if length(valid_mids) < 2
        return Float64[]
    end
    return diff(log.(valid_mids))
end

function excess_kurtosis(x::AbstractVector{<:Real})
    if length(x) < 4
        return NaN
    end
    sigma = std(x)
    if !isfinite(sigma) || sigma == 0
        return NaN
    end
    centered = Float64.(x) .- mean(x)
    return mean((centered ./ sigma) .^ 4) - 3.0
end

function autocorrelation(x::AbstractVector{<:Real}, lag::Int64)
    if lag < 1 || lag >= length(x)
        return NaN
    end
    values = Float64.(x)
    centered = values .- mean(values)
    denom = sum(abs2, centered)
    if denom == 0
        return NaN
    end
    return sum(centered[(lag + 1):end] .* centered[1:(end - lag)]) / denom
end

function autocorrelation_window(x::AbstractVector{<:Real}; max_lag::Int64=10)
    if length(x) < 2
        return Float64[]
    end
    last_lag = min(max_lag, length(x) - 1)
    return [autocorrelation(x, lag) for lag in 1:last_lag]
end

function evaluate_return_series(returns::AbstractVector{<:Real})
    n_returns = length(returns)
    if n_returns == 0
        return (
            n_returns=0,
            mean_return=NaN,
            std_return=NaN,
            excess_kurtosis=NaN,
            raw_acf_lag1=NaN,
            raw_acf_maxabs_1_10=NaN,
            abs_acf_lag1=NaN,
            abs_acf_mean_1_10=NaN,
            stylized_facts_passed=false,
        )
    end

    mean_return = mean(returns)
    std_return = std(returns)
    kurt = excess_kurtosis(returns)
    raw_acfs = autocorrelation_window(returns)
    abs_acfs = autocorrelation_window(abs.(returns))

    raw_acf_lag1 = isempty(raw_acfs) ? NaN : raw_acfs[1]
    raw_acf_maxabs = isempty(raw_acfs) ? NaN : maximum(abs.(raw_acfs))
    abs_acf_lag1 = isempty(abs_acfs) ? NaN : abs_acfs[1]
    abs_acf_mean = isempty(abs_acfs) ? NaN : mean(abs_acfs)

    nondegenerate = (n_returns >= 100) && isfinite(std_return) && (std_return > 0)
    mean_near_zero = nondegenerate && (abs(mean_return) / std_return <= 0.1)
    heavy_tails = isfinite(kurt) && (kurt > 0)
    raw_corr_shape = !isempty(raw_acfs) && (raw_acf_maxabs <= 0.1)
    abs_corr_shape = !isempty(abs_acfs) && (abs_acf_lag1 > 0) && (abs_acf_mean > 0.05)
    stylized_facts_passed = nondegenerate && mean_near_zero && heavy_tails && raw_corr_shape && abs_corr_shape

    return (
        n_returns=n_returns,
        mean_return=mean_return,
        std_return=std_return,
        excess_kurtosis=kurt,
        raw_acf_lag1=raw_acf_lag1,
        raw_acf_maxabs_1_10=raw_acf_maxabs,
        abs_acf_lag1=abs_acf_lag1,
        abs_acf_mean_1_10=abs_acf_mean,
        stylized_facts_passed=stylized_facts_passed,
    )
end

function evaluate_stylized_facts(mid_prices::AbstractVector{<:Real})
    returns = compute_event_time_log_returns(mid_prices)
    return evaluate_return_series(returns)
end
