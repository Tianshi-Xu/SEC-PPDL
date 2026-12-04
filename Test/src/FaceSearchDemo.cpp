#include <Model/FaceSearch.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>

using Model::FaceResNet64;
using Datatype::Tensor;
using Clock = std::chrono::steady_clock;

namespace {

template<typename T>
void Read(std::ifstream &file, T *values, size_t count = 1) {
    if (!file.read(reinterpret_cast<char *>(values), count * sizeof(T))) {
        throw std::runtime_error("Truncated face demo bundle");
    }
}

std::ifstream Open(const std::filesystem::path &path, const std::string &magic) {
    std::ifstream file(path, std::ios::binary);
    char header[4];
    Read(file, header, 4);
    if (std::string(header, 4) != magic) throw std::runtime_error("Invalid bundle: " + path.string());
    return file;
}

void End(std::ifstream &file) {
    if (file.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error("Trailing bundle data");
}

FaceResNet64::Weights LoadWeights(const std::filesystem::path &path) {
    auto file = Open(path, "FRW1");
    uint32_t count = 0;
    Read(file, &count);
    const auto shapes = FaceResNet64::ConvolutionShapes(
        FaceResNet64::Backbone::ResNet18, FaceResNet64::EmbeddingHead::BackboneFeatures);
    if (count != shapes.size()) throw std::runtime_error("Unexpected ResNet18 weight count");
    FaceResNet64::FloatWeights weights(count);
    for (size_t i = 0; i < count; ++i) {
        const auto &shape = shapes[i];
        weights[i].weight = Tensor<float>({shape.out_channels, shape.in_channels, shape.kernel, shape.kernel});
        weights[i].bias = Tensor<float>({shape.out_channels});
        Read(file, weights[i].weight.data().data(), weights[i].weight.size());
        Read(file, weights[i].bias.data().data(), weights[i].bias.size());
    }
    End(file);
    return FaceResNet64::EncodeWeights(weights);
}

Tensor<uint64_t> LoadGallery(const std::filesystem::path &path) {
    auto file = Open(path, "FRG1");
    uint32_t shape[2];
    Read(file, shape, 2);
    if (!shape[0] || shape[0] > 10000 || shape[1] != 512) throw std::runtime_error("Invalid gallery shape");
    Tensor<uint64_t> gallery({shape[0], shape[1]});
    Read(file, gallery.data().data(), gallery.size());
    End(file);
    return gallery;
}

Tensor<uint64_t> LoadImage(const std::filesystem::path &path) {
    auto file = Open(path, "FRI1");
    uint32_t size = 0;
    Read(file, &size);
    Tensor<uint64_t> image({3, 64, 64});
    if (size != image.size()) throw std::runtime_error("Invalid query shape");
    Read(file, image.data().data(), image.size());
    End(file);
    return image;
}

uint64_t RevealToClient(uint64_t share, Model::CryptoPrimitive<uint64_t> &crypto) {
    if (crypto.party == ALICE) {
        crypto.HE->IO->send_data(&share, sizeof(share));
        crypto.HE->IO->flush();
        return 0;
    }
    uint64_t peer = 0;
    crypto.HE->IO->recv_data(&peer, sizeof(peer));
    return (share + peer) & ((uint64_t(1) << FaceResNet64::bitwidth) - 1);
}

std::vector<int64_t> RevealScoresToClient(const Tensor<uint64_t> &shares,
                                         Model::CryptoPrimitive<uint64_t> &crypto) {
    std::vector<int64_t> result(shares.size());
    if (crypto.party == ALICE) {
        crypto.HE->IO->send_data(shares.data().data(), shares.size() * sizeof(uint64_t));
        crypto.HE->IO->flush();
        return result;
    }
    std::vector<uint64_t> peer(shares.size());
    crypto.HE->IO->recv_data(peer.data(), peer.size() * sizeof(uint64_t));
    constexpr uint64_t modulus = uint64_t(1) << FaceResNet64::bitwidth;
    for (size_t i = 0; i < result.size(); ++i) {
        const uint64_t value = (shares(i) + peer[i]) & (modulus - 1);
        result[i] = static_cast<int64_t>(value) - (value >= modulus / 2 ? modulus : 0);
    }
    return result;
}

void CheckSearch(Model::CryptoPrimitive<uint64_t> &crypto) {
    constexpr size_t dimension = 512, rows = 5;
    constexpr uint64_t unit = uint64_t(1) << FaceResNet64::scale;
    // Synthetic public fixtures only; real gallery shares use OS randomness.
    const auto share = [&](uint64_t value, size_t index) {
        const uint64_t mask = 0x9e3779b97f4a7c15ULL * (index + 1);
        return crypto.party == ALICE ? mask : value - mask;
    };
    Tensor<uint64_t> gallery({rows, dimension});
    for (size_t row = 0; row < rows; ++row) for (size_t c = 0; c < dimension; ++c) {
        const uint64_t value = (row == 0 && c == 1) || ((row == 1 || row == 2) && c == 0)
            || (row == 4 && c == 2) ? unit : (row == 3 && c == 0 ? uint64_t(0) - unit : 0);
        gallery(row * dimension + c) = share(value, row * dimension + c);
    }
    for (int direction : {1, 0, -1, 2}) {
        Tensor<uint64_t> query({dimension});
        for (size_t c = 0; c < dimension; ++c) {
            const uint64_t value = direction == 2
                ? (c == 0 ? 4 * unit / 5 : c == 3 ? 3 * unit / 5 : 0)
                : (c == 0 ? direction * unit : 0);
            query(c) = share(value, rows * dimension + c);
        }
        Model::FaceSearch::Details details;
        const auto result = Model::FaceSearch::Search(query, gallery, 0.99, *crypto.fixpoint, &details);
        const uint64_t opened = RevealToClient(result(0), crypto);
        const uint64_t best = RevealToClient(details.best_row(0), crypto);
        const auto scores = RevealScoresToClient(details.similarities, crypto);
        const uint64_t expected = direction == 1 ? 2 : direction == -1 ? 4 : 0;
        const uint64_t expected_best = direction == 0 ? 1 : direction == -1 ? 4 : 2;
        const int64_t positive = direction == 2 ? 800 : direction * 1000;
        const std::vector<int64_t> expected_scores{0, positive, positive, -positive, 0};
        if (crypto.party == BOB) {
            if (opened != expected || best != expected_best) throw std::runtime_error("Shared face search check failed");
            for (size_t row = 0; row < rows; ++row) {
                if (std::abs(scores[row] - expected_scores[row]) > 2) {
                    throw std::runtime_error("Private cosine score differs from clear cosine");
                }
            }
        }
    }
    // All-negative scores and an empty-norm template must not be accepted.
    for (bool zero_gallery : {false, true}) {
        Tensor<uint64_t> query({dimension}), single({1, dimension});
        for (size_t c = 0; c < dimension; ++c) {
            query(c) = share(c == 0 ? uint64_t(0) - unit : 0, c);
            single(c) = share(c == 0 && !zero_gallery ? unit : 0, dimension + c);
        }
        Model::FaceSearch::Details details;
        const auto result = Model::FaceSearch::Search(query, single, 0.99, *crypto.fixpoint, &details);
        const uint64_t opened = RevealToClient(result(0), crypto);
        const uint64_t best = RevealToClient(details.best_row(0), crypto);
        const auto scores = RevealScoresToClient(details.similarities, crypto);
        if (crypto.party == BOB && (opened || best != 1 || scores[0] != (zero_gallery ? 0 : -1000))) {
            throw std::runtime_error("Private cosine zero or negative case failed");
        }
    }
    std::cout << "Search checks passed" << std::endl;
}

double Seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

} // namespace

int main(int argc, char **argv) {
    int party = 0, port = 32500, threads = 16, checks = 0;
    std::string address = "127.0.0.1", directory, query_path;
    double threshold = 0.9638364837907951;
    ArgMapping arguments;
    arguments.arg("r", party, "ALICE = 1, BOB = 2");
    arguments.arg("p", port, "Base port");
    arguments.arg("ip", address, "Server address");
    arguments.arg("dir", directory, "This party's bundle directory");
    arguments.arg("query", query_path, "Client-only preprocessed query bundle");
    arguments.arg("threshold", threshold, "Public cosine threshold");
    arguments.arg("he_threads", threads, "Server HE workers");
    arguments.arg("checks", checks, "Run private search checks instead of a CNN query");
    arguments.parse(argc, argv);
    if ((party != ALICE && party != BOB) || threads < 1 || port < 1 || port > 65532) return 1;
    try {
        const auto setup_start = Clock::now();
        Model::CryptoPrimitive<uint64_t> crypto(party, 3, FaceResNet64::bitwidth, Datatype::VOLE,
            8192, 50, Datatype::OptiEncode, Datatype::HOST, address, port);
        std::cout << "Session setup seconds: " << Seconds(setup_start) << std::endl;
        std::cout << "Setup bytes sent: " << crypto.get_total_comm() << std::endl;
        std::cout << "OT setup bytes sent: " << crypto.get_preprocessing_comm() << std::endl;
        if (checks) {
            CheckSearch(crypto);
            return 0;
        }
        const auto weights = party == ALICE ? LoadWeights(std::filesystem::path(directory) / "weights.bin")
                                            : FaceResNet64::Weights{};
        auto gallery = LoadGallery(std::filesystem::path(directory) / "gallery.bin");
        Tensor<uint64_t> image({3, 64, 64});
        if (party == BOB) image = LoadImage(query_path);
        const auto packing_start = Clock::now();
        FaceResNet64 model(crypto, party == ALICE ? &weights : nullptr, true,
            FaceResNet64::ConvolutionMode::OptiEncode, FaceResNet64::Backbone::ResNet18, threads,
            FaceResNet64::EmbeddingHead::BackboneFeatures);
        std::cout << "Local packing seconds: " << Seconds(packing_start) << std::endl;
        // Both parties begin after server weight packing and client input loading.
        uint8_t ready = 0;
        if (party == ALICE) {
            crypto.HE->IO->recv_data(&ready, 1);
            crypto.HE->IO->send_data(&ready, 1);
            crypto.HE->IO->flush();
        } else {
            crypto.HE->IO->send_data(&ready, 1);
            crypto.HE->IO->flush();
            crypto.HE->IO->recv_data(&ready, 1);
        }
        const auto online_start = Clock::now();
        const auto before = crypto.get_total_comm(), offline_before = crypto.get_preprocessing_comm();
        std::cout << "Private CNN started" << std::endl;
        FaceResNet64::CommunicationStats statistics;
        auto embedding = model.Forward(image, &statistics);
        // Public power-of-two rescaling bounds query coordinates for the
        // 64-bit cosine test; the common scale cancels in cosine similarity.
        crypto.fixpoint->truncate(embedding, 6, FaceResNet64::bitwidth, false, true);
        const double cnn_seconds = Seconds(online_start);
        const auto search_start = Clock::now();
        const auto search_before = crypto.get_total_comm();
        const auto search_offline_before = crypto.get_preprocessing_comm();
        std::cout << "Private search started" << std::endl;
        Model::FaceSearch::Details details;
        const auto result = Model::FaceSearch::Search(embedding, gallery, threshold, *crypto.fixpoint, &details);
        const uint64_t opened = RevealToClient(result(0), crypto);
        const uint64_t best = RevealToClient(details.best_row(0), crypto);
        const auto scores = RevealScoresToClient(details.similarities, crypto);
        const uint64_t offline = crypto.get_preprocessing_comm() - offline_before;
        std::cout << "Search seconds: " << Seconds(search_start) << std::endl;
        std::cout << "CNN seconds: " << cnn_seconds << std::endl;
        std::cout << "End-to-end seconds: " << Seconds(online_start) << std::endl;
        std::cout << "Online bytes sent: " << crypto.get_total_comm() - before - offline << std::endl;
        std::cout << "OT refill bytes sent: " << offline << std::endl;
        std::cout << "Search online bytes sent: " << crypto.get_total_comm() - search_before
            - (crypto.get_preprocessing_comm() - search_offline_before) << std::endl;
        if (party == BOB) {
            std::cout << "Result row plus one: " << opened << std::endl;
            std::cout << "Best candidate row plus one: " << best << std::endl;
            std::cout << "Cosine scores in thousandths:";
            for (const int64_t score : scores) std::cout << " " << score;
            std::cout << std::endl;
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
