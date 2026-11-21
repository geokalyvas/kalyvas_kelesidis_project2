#include "image_processing.hpp"
#include <iostream>
#include <cmath>
#include <limits>
#include <random>
#include <algorithm>
#include <cstring>

#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>

static inline float squaredDistance(const float* __restrict a, const float* __restrict b, size_t dim = SIFT_DIM) {
    float dist = 0.0f;
    #pragma GCC ivdep
    for (size_t i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return dist;
}

std::vector<float> extractSIFT(const std::string& image_path, size_t& num_descriptors) {
    num_descriptors = 0;
    cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        std::cerr << "Σφάλμα: Αδυναμία ανάγνωσης εικόνας: " << image_path << "\n";
        return {};
    }

    cv::Ptr<cv::SIFT> detector = cv::SIFT::create(0);
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;

    detector->detectAndCompute(image, cv::noArray(), keypoints, descriptors);

    if (descriptors.empty() || descriptors.cols != static_cast<int>(SIFT_DIM)) {
        return {};
    }

    num_descriptors = static_cast<size_t>(descriptors.rows);
    std::vector<float> result(num_descriptors * SIFT_DIM);

    if (descriptors.isContinuous()) {
        std::memcpy(result.data(), descriptors.ptr<float>(), num_descriptors * SIFT_DIM * sizeof(float));
    } else {
        for (size_t r = 0; r < num_descriptors; ++r) {
            std::memcpy(result.data() + r * SIFT_DIM, descriptors.ptr<float>(static_cast<int>(r)), SIFT_DIM * sizeof(float));
        }
    }

    return result;
}

SIFTFeatures extractSIFTFeatures(const std::string& image_path) {
    SIFTFeatures feat;
    cv::Mat image = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        std::cerr << "Σφάλμα: Αδυναμία ανάγνωσης εικόνας: " << image_path << "\n";
        return feat;
    }

    feat.width = image.cols;
    feat.height = image.rows;

    cv::Ptr<cv::SIFT> detector = cv::SIFT::create(0);
    std::vector<cv::KeyPoint> kps;
    cv::Mat descriptors;

    detector->detectAndCompute(image, cv::noArray(), kps, descriptors);

    if (descriptors.empty() || descriptors.cols != static_cast<int>(SIFT_DIM)) {
        return feat;
    }

    feat.num_descriptors = static_cast<size_t>(descriptors.rows);
    feat.keypoints.resize(feat.num_descriptors);
    for (size_t i = 0; i < feat.num_descriptors; ++i) {
        feat.keypoints[i] = {static_cast<double>(kps[i].pt.x), static_cast<double>(kps[i].pt.y)};
    }

    feat.descriptors.resize(feat.num_descriptors * SIFT_DIM);
    if (descriptors.isContinuous()) {
        std::memcpy(feat.descriptors.data(), descriptors.ptr<float>(), feat.num_descriptors * SIFT_DIM * sizeof(float));
    } else {
        for (size_t r = 0; r < feat.num_descriptors; ++r) {
            std::memcpy(feat.descriptors.data() + r * SIFT_DIM, descriptors.ptr<float>(static_cast<int>(r)), SIFT_DIM * sizeof(float));
        }
    }

    return feat;
}

std::vector<float> buildVocabulary(
    const std::string& hp_path, 
    const DatasetSplit& dataset, 
    int K, 
    int S, 
    unsigned int seed, 
    int max_iters
) {
    std::mt19937 rng(seed);
    std::vector<float> all_descriptors;
    all_descriptors.reserve(dataset.train.size() * 6 * static_cast<size_t>(S) * SIFT_DIM);

    std::cout << "\n--- Συλλογή Δεδομένων Training (Έως " << S << " ανά εικόνα) ---\n";
    for (const auto& seq : dataset.train) {
        for (int i = 1; i <= 6; ++i) {
            std::string img_path = hp_path + "/" + seq + "/" + std::to_string(i) + ".ppm";
            size_t n_descs = 0;
            std::vector<float> descs = extractSIFT(img_path, n_descs);

            if (n_descs == 0) continue;

            if (static_cast<int>(n_descs) <= S) {
                all_descriptors.insert(all_descriptors.end(), descs.begin(), descs.end());
            } else {
                std::vector<size_t> idx(n_descs);
                for (size_t j = 0; j < n_descs; ++j) idx[j] = j;
                std::shuffle(idx.begin(), idx.end(), rng);

                size_t cur_size = all_descriptors.size();
                all_descriptors.resize(cur_size + static_cast<size_t>(S) * SIFT_DIM);
                float* dst = all_descriptors.data() + cur_size;

                for (int j = 0; j < S; ++j) {
                    const float* src = descs.data() + idx[j] * SIFT_DIM;
                    std::memcpy(dst + j * SIFT_DIM, src, SIFT_DIM * sizeof(float));
                }
            }
        }
    }

    size_t N = all_descriptors.size() / SIFT_DIM;
    std::cout << "Συνολικά εκπαιδευτικά σημεία N: " << N << "\n";

    if (N == 0 || static_cast<size_t>(K) > N) {
        std::cerr << "Σφάλμα: Ανεπαρκή σημεία για K = " << K << "\n";
        return {};
    }

    std::vector<size_t> sample_indices(N);
    for (size_t i = 0; i < N; ++i) sample_indices[i] = i;
    std::shuffle(sample_indices.begin(), sample_indices.end(), rng);

    std::vector<float> centers(static_cast<size_t>(K) * SIFT_DIM);
    for (int k = 0; k < K; ++k) {
        const float* src = all_descriptors.data() + sample_indices[k] * SIFT_DIM;
        std::memcpy(centers.data() + k * SIFT_DIM, src, SIFT_DIM * sizeof(float));
    }

    std::cout << "Εκτέλεση K-means (K=" << K << ")\n";
    std::vector<int> assignments(N, -1);

    for (int iter = 0; iter < max_iters; ++iter) {
        size_t changes = 0;

        #pragma omp parallel for schedule(static) reduction(+:changes)
        for (size_t i = 0; i < N; ++i) {
            const float* point = all_descriptors.data() + i * SIFT_DIM;
            float min_dist = std::numeric_limits<float>::max();
            int best_cluster = 0;

            for (int k = 0; k < K; ++k) {
                float dist = squaredDistance(point, centers.data() + k * SIFT_DIM);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_cluster = k;
                }
            }

            if (assignments[i] != best_cluster) {
                assignments[i] = best_cluster;
                changes++;
            }
        }

        if (changes == 0 && iter > 0) {
            std::cout << "Σύγκλιση K-means στην επανάληψη " << iter + 1 << ".\n";
            break;
        }

        std::vector<double> new_centers(static_cast<size_t>(K) * SIFT_DIM, 0.0);
        std::vector<size_t> counts(K, 0);

        for (size_t i = 0; i < N; ++i) {
            int cluster = assignments[i];
            counts[cluster]++;
            const float* pt = all_descriptors.data() + i * SIFT_DIM;
            double* nc = new_centers.data() + cluster * SIFT_DIM;

            #pragma GCC ivdep
            for (size_t d = 0; d < SIFT_DIM; ++d) {
                nc[d] += static_cast<double>(pt[d]);
            }
        }

        for (int k = 0; k < K; ++k) {
            float* c = centers.data() + k * SIFT_DIM;
            if (counts[k] > 0) {
                double inv_count = 1.0 / static_cast<double>(counts[k]);
                const double* nc = new_centers.data() + k * SIFT_DIM;
                for (size_t d = 0; d < SIFT_DIM; ++d) {
                    c[d] = static_cast<float>(nc[d] * inv_count);
                }
            } else {
                std::uniform_int_distribution<size_t> dist_n(0, N - 1);
                size_t rand_idx = dist_n(rng);
                std::memcpy(c, all_descriptors.data() + rand_idx * SIFT_DIM, SIFT_DIM * sizeof(float));
            }
        }
    }

    std::cout << "Το λεξιλόγιο ολοκληρώθηκε (" << K << " κέντρα).\n";
    return centers;
}

std::vector<float> computeImageVectorFromDescriptors(
    const float* descriptors_data,
    size_t num_descriptors,
    const std::vector<float>& vocabulary,
    size_t K
) {
    std::vector<float> image_vector(K, 0.0f);
    if (num_descriptors == 0 || descriptors_data == nullptr || vocabulary.size() < K * SIFT_DIM) {
        return image_vector;
    }

    for (size_t i = 0; i < num_descriptors; ++i) {
        const float* desc = descriptors_data + i * SIFT_DIM;
        float min_dist = std::numeric_limits<float>::max();
        size_t closest_cluster = 0;

        for (size_t k = 0; k < K; ++k) {
            float dist = squaredDistance(desc, vocabulary.data() + k * SIFT_DIM);
            if (dist < min_dist) {
                min_dist = dist;
                closest_cluster = k;
            }
        }
        image_vector[closest_cluster] += 1.0f;
    }

    float inv_total = 1.0f / static_cast<float>(num_descriptors);
    for (size_t k = 0; k < K; ++k) {
        image_vector[k] *= inv_total;
    }

    return image_vector;
}

std::vector<float> computeImageVector(
    const std::string& image_path, 
    const std::vector<float>& vocabulary,
    size_t K
) {
    size_t n_descs = 0;
    std::vector<float> descriptors = extractSIFT(image_path, n_descs);
    return computeImageVectorFromDescriptors(descriptors.data(), n_descs, vocabulary, K);
}