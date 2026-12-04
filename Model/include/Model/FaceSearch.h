#pragma once
#include <Model/FaceResNet.h>

namespace Model {

class FaceSearch {
    public:
        static constexpr int similarity_scale = 1000;
        struct Details {
            // Arithmetic shares of signed cosine scores in thousandths.
            Datatype::Tensor<uint64_t> similarities;
            // A share of the winning row_index+1, even if verification fails.
            Datatype::Tensor<uint64_t> best_row;
        };

        // Additive Q12 shares in Z/(2^37). Gallery rows are unit templates
        // normalized by their owner before sharing. Query coordinates lie
        // in [-1, 1], with dimension <=512. Without details, ranking uses
        // template dot products. With details, securely compute signed cosine
        // scores on a 0.001 grid, then select their maximum (first row on ties).
        // Squared grid thresholds round upward at Q24; scores are approximate.
        // Returns a share of row_index+1, or zero when the cosine check fails.
        // All outputs remain shared. The caller chooses what to reveal.
        static Datatype::Tensor<uint64_t> Search(
            const Datatype::Tensor<uint64_t> &query,
            const Datatype::Tensor<uint64_t> &gallery, double threshold,
            NonlinearOperator::FixPoint<uint64_t> &fixpoint, Details *details = nullptr);
};

} // namespace Model
