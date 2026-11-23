using DataFrames

price_present(x::Real) = isfinite(x)
price_present(x) = false

function empty_validation_failure_report()
    return DataFrame(
        split=String[],
        episode_id=String[],
        seed=Int64[],
        row_index=Int64[],
        side=String[],
        level=Int64[],
        violated_rule=String[],
        best_bid=Float64[],
        best_ask=Float64[],
        price=Float64[],
        size=Float64[],
    )
end

function push_validation_failure!(
    failures::DataFrame,
    split::String,
    episode_id::String,
    seed::Int64,
    row_index::Int64,
    side::String,
    level::Int64,
    violated_rule::String,
    best_bid::Real,
    best_ask::Real,
    price::Real,
    size::Real,
)
    push!(failures, (
        split,
        episode_id,
        seed,
        row_index,
        side,
        level,
        violated_rule,
        Float64(best_bid),
        Float64(best_ask),
        Float64(price),
        Float64(size),
    ))
end

function validate_side!(
    failures::DataFrame,
    row,
    split::String,
    episode_id::String,
    seed::Int64,
    row_index::Int64,
    side::String,
    levels::Int64,
)
    row_valid = true
    prev_price = NaN
    seen_missing = false

    for level in 1:levels
        price_col = Symbol("$(side)_$(level)_price")
        size_col = Symbol("$(side)_$(level)_size")
        price = row[price_col]
        size = row[size_col]
        has_price = price_present(price)

        if !has_price
            if size != 0
                push_validation_failure!(
                    failures,
                    split,
                    episode_id,
                    seed,
                    row_index,
                    side,
                    level,
                    "rule_6_price_missing_with_size_present",
                    row.best_bid,
                    row.best_ask,
                    price,
                    size,
                )
                row_valid = false
            end
            seen_missing = true
            continue
        end

        if size <= 0
            push_validation_failure!(
                failures,
                split,
                episode_id,
                seed,
                row_index,
                side,
                level,
                "rule_4_non_positive_size",
                row.best_bid,
                row.best_ask,
                price,
                size,
            )
            push_validation_failure!(
                failures,
                split,
                episode_id,
                seed,
                row_index,
                side,
                level,
                "rule_6_price_present_with_non_positive_size",
                row.best_bid,
                row.best_ask,
                price,
                size,
            )
            row_valid = false
        end

        if seen_missing
            push_validation_failure!(
                failures,
                split,
                episode_id,
                seed,
                row_index,
                side,
                level,
                "rule_5_non_contiguous_levels",
                row.best_bid,
                row.best_ask,
                price,
                size,
            )
            row_valid = false
        end

        if !isnan(prev_price)
            if side == "bid" && !(prev_price > price)
                push_validation_failure!(
                    failures,
                    split,
                    episode_id,
                    seed,
                    row_index,
                    side,
                    level,
                    "rule_2_bid_levels_not_strictly_decreasing",
                    row.best_bid,
                    row.best_ask,
                    price,
                    size,
                )
                row_valid = false
            elseif side == "ask" && !(prev_price < price)
                push_validation_failure!(
                    failures,
                    split,
                    episode_id,
                    seed,
                    row_index,
                    side,
                    level,
                    "rule_3_ask_levels_not_strictly_increasing",
                    row.best_bid,
                    row.best_ask,
                    price,
                    size,
                )
                row_valid = false
            end
        end
        prev_price = price
    end

    return row_valid
end

function validate_lob(
    lob::DataFrame;
    split::String,
    episode_id::String,
    seed::Int64,
    levels::Int64,
)
    failures = empty_validation_failure_report()
    valid_rows = trues(nrow(lob))

    for row_index in 1:nrow(lob)
        row = lob[row_index, :]
        row_valid = true

        if price_present(row.best_bid) && price_present(row.best_ask) && !(row.best_bid < row.best_ask)
            push_validation_failure!(
                failures,
                split,
                episode_id,
                seed,
                row_index,
                "",
                0,
                "rule_1_best_bid_not_less_than_best_ask",
                row.best_bid,
                row.best_ask,
                NaN,
                NaN,
            )
            row_valid = false
        end

        row_valid &= validate_side!(
            failures,
            row,
            split,
            episode_id,
            seed,
            row_index,
            "bid",
            levels,
        )
        row_valid &= validate_side!(
            failures,
            row,
            split,
            episode_id,
            seed,
            row_index,
            "ask",
            levels,
        )
        valid_rows[row_index] = row_valid
    end

    final_valid_mid = NaN
    for row_index in nrow(lob):-1:1
        if valid_rows[row_index]
            mid = lob.mid_price[row_index]
            if price_present(mid) && mid > 0
                final_valid_mid = Float64(mid)
                break
            end
        end
    end

    if isnan(final_valid_mid)
        push_validation_failure!(
            failures,
            split,
            episode_id,
            seed,
            0,
            "",
            0,
            "no_final_valid_mid",
            NaN,
            NaN,
            NaN,
            NaN,
        )
    end

    return (; valid_rows, failures, final_valid_mid)
end
