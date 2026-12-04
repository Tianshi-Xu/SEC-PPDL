#include <Model/FaceSearch.h>
#include <cmath>
#include <stdexcept>

namespace Model {

namespace {

Datatype::Tensor<uint64_t> CosineScores(const Datatype::Tensor<uint64_t> &query,
    const Datatype::Tensor<uint64_t> &gallery, const Datatype::Tensor<uint64_t> &dots,
    NonlinearOperator::FixPoint<uint64_t> &fixpoint) {
    using Datatype::Tensor;
    constexpr int bits = FaceResNet64::bitwidth, wide_bits = 64, threshold_bits = 24;
    constexpr uint64_t half_ring = uint64_t(1) << (bits - 1);
    constexpr uint64_t threshold_scale = uint64_t(1) << threshold_bits;
    constexpr size_t levels = FaceSearch::similarity_scale;
    const size_t rows = gallery.shape()[0], dimension = query.size();
    Tensor<uint64_t> vectors({rows + 1, dimension});
    for (size_t c = 0; c < dimension; ++c) vectors(c) = query(c);
    for (size_t i = 0; i < gallery.size(); ++i) vectors(dimension + i) = gallery(i);
    const auto squares = fixpoint.Multiply(vectors, vectors, bits);
    Tensor<uint64_t> norms({rows + 1});
    for (size_t row = 0; row <= rows; ++row) for (size_t c = 0; c < dimension; ++c) {
        norms(row) += squares(row * dimension + c);
    }
    Tensor<uint64_t> wide({3, rows});
    for (size_t row = 0; row < rows; ++row) {
        wide(row) = dots(row);
        wide(rows + row) = norms(0);
        wide(2 * rows + row) = norms(row + 1);
    }
    if (fixpoint.party == ALICE) for (auto &value : wide.data()) value += half_ring;
    fixpoint.extend(wide, bits, wide_bits);
    if (fixpoint.party == ALICE) for (auto &value : wide.data()) value -= half_ring;
    Tensor<uint64_t> left({2, rows}), right(left.shape());
    for (size_t row = 0; row < rows; ++row) {
        left(row) = right(row) = wide(row);
        left(rows + row) = wide(rows + row);
        right(rows + row) = wide(2 * rows + row);
    }
    const auto products = fixpoint.Multiply(left, right, wide_bits);
    Tensor<uint64_t> high({rows});
    for (size_t row = 0; row < rows; ++row) high(row) = products(rows + row);
    fixpoint.truncate(high, threshold_bits, wide_bits, false, false);

    // Evaluate all public score thresholds in one batch. Splitting the norm
    // product before scaling prevents overflow, without opening dot products,
    // norms, comparison bits, or any feature coordinates.
    Tensor<uint64_t> low({rows, levels}), difference(low.shape());
    for (size_t row = 0; row < rows; ++row) for (size_t k = 1; k <= levels; ++k) {
        const uint64_t coefficient = (k * k * threshold_scale + levels * levels - 1) / (levels * levels);
        low(row * levels + k - 1) = (products(rows + row) - high(row) * threshold_scale) * coefficient;
        if (fixpoint.party == ALICE) low(row * levels + k - 1) += threshold_scale - 1;
    }
    fixpoint.truncate(low, threshold_bits, wide_bits, false, false);
    for (size_t row = 0; row < rows; ++row) for (size_t k = 1; k <= levels; ++k) {
        const uint64_t coefficient = (k * k * threshold_scale + levels * levels - 1) / (levels * levels);
        difference(row * levels + k - 1) = products(row) - high(row) * coefficient
                                          - low(row * levels + k - 1);
    }
    Tensor<uint8_t> below(difference.shape());
    fixpoint.less_than_zero(difference, below, wide_bits);
    const uint8_t flip = fixpoint.party == ALICE;
    for (auto &value : below.data()) value ^= flip;
    Tensor<uint64_t> ones(difference.shape()), passed(difference.shape());
    if (fixpoint.party == ALICE) std::fill(ones.data().begin(), ones.data().end(), 1);
    fixpoint.mux(below, ones, passed, bits, bits);
    Tensor<uint64_t> magnitude({rows});
    for (size_t row = 0; row < rows; ++row) for (size_t k = 0; k < levels; ++k) {
        magnitude(row) += passed(row * levels + k);
    }
    Tensor<uint64_t> checks({2, rows});
    for (size_t row = 0; row < rows; ++row) {
        checks(row) = wide(row);
        checks(rows + row) = products(rows + row) - (fixpoint.party == ALICE ? 1 : 0);
    }
    Tensor<uint8_t> flags(checks.shape());
    fixpoint.less_than_zero(checks, flags, wide_bits);
    Tensor<uint8_t> negative({rows}), valid_norm({rows});
    for (size_t row = 0; row < rows; ++row) {
        negative(row) = flags(row);
        valid_norm(row) = flags(rows + row) ^ flip;
    }
    Tensor<uint64_t> selected({rows}), signed_score({rows}), result({rows});
    fixpoint.mux(negative, magnitude, selected, bits, bits);
    for (size_t row = 0; row < rows; ++row) signed_score(row) = magnitude(row) - 2 * selected(row);
    fixpoint.mux(valid_norm, signed_score, result, bits, bits);
    result.bitwidth = bits;
    return result;
}

} // namespace

Datatype::Tensor<uint64_t> FaceSearch::Search(const Datatype::Tensor<uint64_t> &query,
    const Datatype::Tensor<uint64_t> &gallery, double threshold,
    NonlinearOperator::FixPoint<uint64_t> &fixpoint, Details *details) {
    using Datatype::Tensor;
    constexpr int bits = FaceResNet64::bitwidth;
    if (query.shape().size() != 1 || !query.size() || query.size() > 512 ||
        gallery.shape().size() != 2 || !gallery.shape()[0] || gallery.shape()[1] != query.size() ||
        !std::isfinite(threshold) || threshold <= 0 || threshold > 1) {
        throw std::invalid_argument("Invalid face search dimensions or threshold");
    }
    const size_t dimension = query.size(), rows = gallery.shape()[0];
    Tensor<uint64_t> repeated(gallery.shape());
    for (size_t row = 0; row < rows; ++row) for (size_t c = 0; c < dimension; ++c) {
        repeated(row * dimension + c) = query(c);
    }
    const auto products = fixpoint.Multiply(repeated, gallery, bits);
    Tensor<uint64_t> values({rows}), indices({rows});
    auto candidates = gallery;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t c = 0; c < dimension; ++c) values(row) += products(row * dimension + c);
        if (fixpoint.party == ALICE) indices(row) = row + 1;
    }
    if (details) {
        details->similarities = CosineScores(query, gallery, values, fixpoint);
        values = details->similarities;
    }
    // Parallel tournament: each round retains the score, row index and template.
    while (values.size() > 1) {
        const size_t count = values.size(), pairs = count / 2, width = dimension + 2;
        Tensor<uint64_t> difference({pairs});
        for (size_t p = 0; p < pairs; ++p) difference(p) = values(2 * p) - values(2 * p + 1);
        Tensor<uint8_t> choose_right({pairs});
        fixpoint.less_than_zero(difference, choose_right, bits);
        Tensor<uint8_t> choices({pairs, width});
        Tensor<uint64_t> delta({pairs, width}), selected(delta.shape());
        for (size_t p = 0; p < pairs; ++p) {
            for (size_t c = 0; c < width; ++c) choices(p * width + c) = choose_right(p);
            delta(p * width) = values(2 * p + 1) - values(2 * p);
            delta(p * width + 1) = indices(2 * p + 1) - indices(2 * p);
            for (size_t c = 0; c < dimension; ++c) {
                delta(p * width + c + 2) = candidates((2 * p + 1) * dimension + c)
                                        - candidates(2 * p * dimension + c);
            }
        }
        fixpoint.mux(choices, delta, selected, bits, bits);
        Tensor<uint64_t> next_values({(count + 1) / 2}), next_indices(next_values.shape());
        Tensor<uint64_t> next_candidates({(count + 1) / 2, dimension});
        for (size_t p = 0; p < pairs; ++p) {
            next_values(p) = values(2 * p) + selected(p * width);
            next_indices(p) = indices(2 * p) + selected(p * width + 1);
            for (size_t c = 0; c < dimension; ++c) {
                next_candidates(p * dimension + c) = candidates(2 * p * dimension + c)
                                                   + selected(p * width + c + 2);
            }
        }
        if (count & 1) {
            next_values(pairs) = values(count - 1);
            next_indices(pairs) = indices(count - 1);
            for (size_t c = 0; c < dimension; ++c) {
                next_candidates(pairs * dimension + c) = candidates((count - 1) * dimension + c);
            }
        }
        values = std::move(next_values);
        indices = std::move(next_indices);
        candidates = std::move(next_candidates);
    }
    candidates.reshape({dimension});
    if (details) details->best_row = indices;
    const uint8_t match = FaceResNet64::MatchEmbeddings(query, candidates, threshold, fixpoint);
    Tensor<uint8_t> match_share({1}, {match});
    Tensor<uint64_t> result({1});
    fixpoint.mux(match_share, indices, result, bits, bits);
    result.bitwidth = bits;
    return result;
}

} // namespace Model
