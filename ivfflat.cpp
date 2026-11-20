#include "ivfflat.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <queue>
// Προαιρετικά, μπορείς να κάνεις #include <omp.h> αν χρειαστείς συναρτήσεις του OpenMP στο μέλλον, 
// αλλά για τα #pragma omp δεν είναι αυστηρά απαραίτητο.

IVFFlat::IVFFlat(int clusters, int probes, int seed) 
    : num_clusters(clusters), nprobe(probes), random_seed(seed) {}

inline float IVFFlat::squaredDistance(const float* __restrict__ a, const float* __restrict__ b, size_t d) {
    float sum = 0.0f;
    #pragma GCC unroll 4
    for (size_t i = 0; i < d; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

void IVFFlat::runKMeans(const std::vector<const std::vector<float>*>& data, 
                        int k, 
                        int max_iters, 
                        std::vector<std::vector<float>>& out_centroids, 
                        std::vector<int>& out_labels) {
    size_t num_vectors = data.size();
    if (num_vectors == 0 || k <= 0 || data[0] == nullptr) return;

    size_t dim = data[0]->size();
    out_centroids.assign(k, std::vector<float>(dim, 0.0f));
    out_labels.assign(num_vectors, -1);

    std::mt19937 rng(static_cast<unsigned int>(random_seed));

    // --- K-means++ Initialization ---
    std::uniform_int_distribution<size_t> uniform_dist(0, num_vectors - 1);
    out_centroids[0] = *data[uniform_dist(rng)];

    std::vector<float> min_distances_sq(num_vectors);
    for (size_t i = 0; i < num_vectors; ++i) {
        min_distances_sq[i] = squaredDistance(data[i]->data(), out_centroids[0].data(), dim);
    }

    for (int c = 1; c < k; ++c) {
        double sum_dist_sq = 0.0;
        for (size_t i = 0; i < num_vectors; ++i) {
            sum_dist_sq += min_distances_sq[i];
        }

        if (sum_dist_sq <= 1e-9) {
            out_centroids[c] = *data[uniform_dist(rng)];
        } else {
            std::uniform_real_distribution<double> prob_dist(0.0, sum_dist_sq);
            double threshold = prob_dist(rng);
            double cumulative = 0.0;
            size_t chosen_idx = num_vectors - 1;

            for (size_t i = 0; i < num_vectors; ++i) {
                cumulative += min_distances_sq[i];
                if (cumulative >= threshold) {
                    chosen_idx = i;
                    break;
                }
            }
            out_centroids[c] = *data[chosen_idx];
        }

        // Ενημέρωση των ελάχιστων αποστάσεων - ΠΑΡΑΛΛΗΛΟΠΟΙΗΜΕΝΟ
        #pragma omp parallel for
        for (size_t i = 0; i < num_vectors; ++i) {
            float dist_sq = squaredDistance(data[i]->data(), out_centroids[c].data(), dim);
            if (dist_sq < min_distances_sq[i]) {
                min_distances_sq[i] = dist_sq;
            }
        }
    }

    // --- Lloyd's Algorithm ---
    std::vector<size_t> cluster_counts(k, 0);
    std::vector<float> centroid_sums(k * dim, 0.0f);
    const float tolerance = 1e-4f;

    for (int iter = 0; iter < max_iters; ++iter) {
        int changed_assignments = 0;

        // Βήμα Ανάθεσης (Assignment) - ΠΑΡΑΛΛΗΛΟΠΟΙΗΜΕΝΟ με reduction
        #pragma omp parallel for reduction(+:changed_assignments)
        for (size_t i = 0; i < num_vectors; ++i) {
            float best_dist_sq = std::numeric_limits<float>::max();
            int best_cluster = 0;
            const float* vec_ptr = data[i]->data();

            for (int c = 0; c < k; ++c) {
                float dist_sq = squaredDistance(vec_ptr, out_centroids[c].data(), dim);
                if (dist_sq < best_dist_sq) {
                    best_dist_sq = dist_sq;
                    best_cluster = c;
                }
            }

            if (out_labels[i] != best_cluster) {
                out_labels[i] = best_cluster;
                changed_assignments++;
            }
        }

        // Βήμα Ενημέρωσης (Update) - (Παραμένει σειριακό διότι είναι αρκετά γρήγορο και εμπεριέχει data dependencies)
        std::fill(cluster_counts.begin(), cluster_counts.end(), 0);
        std::fill(centroid_sums.begin(), centroid_sums.end(), 0.0f);

        for (size_t i = 0; i < num_vectors; ++i) {
            int c = out_labels[i];
            cluster_counts[c]++;
            const float* vec_ptr = data[i]->data();
            float* sum_ptr = &centroid_sums[c * dim];
            for (size_t d = 0; d < dim; ++d) {
                sum_ptr[d] += vec_ptr[d];
            }
        }

        float max_shift_sq = 0.0f;
        for (int c = 0; c < k; ++c) {
            if (cluster_counts[c] > 0) {
                float inv_count = 1.0f / static_cast<float>(cluster_counts[c]);
                float shift_sq = 0.0f;
                const float* sum_ptr = &centroid_sums[c * dim];
                float* centroid_ptr = out_centroids[c].data();

                for (size_t d = 0; d < dim; ++d) {
                    float updated_val = sum_ptr[d] * inv_count;
                    float diff = updated_val - centroid_ptr[d];
                    shift_sq += diff * diff;
                    centroid_ptr[d] = updated_val;
                }
                if (shift_sq > max_shift_sq) {
                    max_shift_sq = shift_sq;
                }
            } else {
                out_centroids[c] = *data[uniform_dist(rng)];
            }
        }

        if (changed_assignments == 0 || (iter > 0 && max_shift_sq < tolerance)) {
            break;
        }
    }
}

void IVFFlat::build(const std::vector<DatabaseImage>& database) {
    if (database.empty()) return;

    int num_vectors = static_cast<int>(database.size());

    // Fallback για τον αριθμό των clusters αν δεν δοθεί από τη main
    if (num_clusters <= 0) {
        num_clusters = static_cast<int>(std::ceil(std::pow(num_vectors, 0.25))); 
    }
    if (num_clusters > num_vectors) {
        num_clusters = num_vectors;
    }

    inverted_lists.clear();
    inverted_lists.resize(num_clusters);

    // 1. Δημιουργία τυχαίου δείγματος μεγέθους sqrt(n)
    int train_size = static_cast<int>(std::ceil(std::sqrt(num_vectors)));
    
    std::vector<const std::vector<float>*> train_ptrs;
    train_ptrs.reserve(train_size);
    
    std::vector<int> indices(num_vectors);
    for (int i = 0; i < num_vectors; ++i) indices[i] = i;
    
    std::mt19937 rng(static_cast<unsigned int>(random_seed));
    std::shuffle(indices.begin(), indices.end(), rng);
    
    for (int i = 0; i < train_size; ++i) {
        train_ptrs.push_back(&database[indices[i]].feature_vector);
    }

    // 2. Εκπαίδευση k-means ΜΟΝΟ στο δείγμα
    std::vector<int> train_labels;
    runKMeans(train_ptrs, num_clusters, 50, centroids, train_labels);

    // 3. Ανάθεση (Assignment) ΟΛΩΝ των διανυσμάτων στο κοντινότερο κέντρο - ΠΑΡΑΛΛΗΛΟΠΟΙΗΜΕΝΟ
    size_t dim = database[0].feature_vector.size();
    
    #pragma omp parallel for
    for (int i = 0; i < num_vectors; ++i) {
        const float* vec_ptr = database[i].feature_vector.data();
        float best_dist_sq = std::numeric_limits<float>::max();
        int best_cluster = 0;

        for (int c = 0; c < num_clusters; ++c) {
            float dist_sq = squaredDistance(vec_ptr, centroids[c].data(), dim);
            if (dist_sq < best_dist_sq) {
                best_dist_sq = dist_sq;
                best_cluster = c;
            }
        }
        
        // Critical section για thread-safe εγγραφή στο vector του συγκεκριμένου cluster
        #pragma omp critical
        {
            inverted_lists[best_cluster].push_back(&database[i]);
        }
    }
}

std::vector<std::string> IVFFlat::search(const std::vector<float>& query, int top_k) {
    if (centroids.empty() || top_k <= 0) return {};

    size_t dim = query.size();
    const float* query_ptr = query.data();

    std::vector<std::pair<float, int>> centroid_distances;
    centroid_distances.reserve(num_clusters);

    // ΑΥΣΤΗΡΑ ΣΕΙΡΙΑΚΗ ΕΚΤΕΛΕΣΗ ΒΑΣΕΙ ΟΔΗΓΙΩΝ - Κανένα #pragma omp εδώ!
    for (int i = 0; i < num_clusters; ++i) {
        float dist_sq = squaredDistance(query_ptr, centroids[i].data(), dim);
        centroid_distances.push_back({dist_sq, i});
    }

    int limit_probes = std::min(nprobe, num_clusters);

    // O(k) επιλογή των nprobe μικρότερων και ταξινόμηση μόνο αυτών
    std::nth_element(centroid_distances.begin(), 
                     centroid_distances.begin() + limit_probes, 
                     centroid_distances.end());
    std::sort(centroid_distances.begin(), 
              centroid_distances.begin() + limit_probes);

    // Max-heap μεγέθους top_k
    std::priority_queue<std::pair<float, std::string>> max_heap;

    for (int i = 0; i < limit_probes; ++i) {
        int cluster_idx = centroid_distances[i].second;
        for (const auto* img : inverted_lists[cluster_idx]) {
            float dist_sq = squaredDistance(query_ptr, img->feature_vector.data(), dim);
            
            if (static_cast<int>(max_heap.size()) < top_k) {
                max_heap.push({dist_sq, img->id});
            } else if (dist_sq < max_heap.top().first) {
                max_heap.pop();
                max_heap.push({dist_sq, img->id});
            }
        }
    }

    int count = static_cast<int>(max_heap.size());
    std::vector<std::string> results(count);
    for (int i = count - 1; i >= 0; --i) {
        results[i] = max_heap.top().second;
        max_heap.pop();
    }

    return results;
}