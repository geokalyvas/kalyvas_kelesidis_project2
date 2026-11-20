#include "ivfpq.hpp"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <random>
#include <limits>
#include <queue>
#include <omp.h> // Απαραίτητο για τον παραλληλισμό

IVFPQ::IVFPQ(int clusters, int nprobe_val, int m_val, int nbits_val, int seed_val)
    : num_clusters(clusters),
      nprobe(nprobe_val),
      m(m_val),
      nbits(nbits_val),
      k_pq(1 << nbits_val),
      seed(seed_val),
      vec_dim(0),
      sub_dim(0) {}

// Υπολογισμός τετραγωνικής ευκλείδειας απόστασης με 4-way loop unrolling
inline float IVFPQ::squared_euclidean(const float* a, const float* b, int dim) {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int d = 0;
    for (; d + 3 < dim; d += 4) {
        float diff0 = a[d]     - b[d];
        float diff1 = a[d + 1] - b[d + 1];
        float diff2 = a[d + 2] - b[d + 2];
        float diff3 = a[d + 3] - b[d + 3];
        sum0 += diff0 * diff0;
        sum1 += diff1 * diff1;
        sum2 += diff2 * diff2;
        sum3 += diff3 * diff3;
    }
    float dist = (sum0 + sum1) + (sum2 + sum3);
    for (; d < dim; ++d) {
        float diff = a[d] - b[d];
        dist += diff * diff;
    }
    return dist;
}

// k-means με επίπεδη συνεχή μνήμη (Cache-friendly & SIMD-friendly)
void IVFPQ::run_kmeans_flat(const float* data,
                            int n,
                            int dim,
                            int k,
                            int max_iters,
                            float* centroids,
                            std::vector<int>& assignments,
                            int current_seed) {
    if (n == 0 || k <= 0) return;

    int effective_k = std::min(k, n);
    assignments.assign(n, 0);

    // Αρχικοποίηση κέντρων με σταθερό seed
    std::mt19937 rng(current_seed);
    std::vector<int> indices(n);
    for (int i = 0; i < n; ++i) indices[i] = i;
    std::shuffle(indices.begin(), indices.end(), rng);

    for (int i = 0; i < effective_k; ++i) {
        const float* src = data + static_cast<size_t>(indices[i]) * dim;
        float* dst = centroids + static_cast<size_t>(i) * dim;
        std::copy(src, src + dim, dst);
    }
    for (int i = effective_k; i < k; ++i) {
        const float* src = data + static_cast<size_t>(indices[i % n]) * dim;
        float* dst = centroids + static_cast<size_t>(i) * dim;
        std::copy(src, src + dim, dst);
    }

    std::vector<float> new_centroids(static_cast<size_t>(k) * dim, 0.0f);
    std::vector<int> counts(k, 0);

    for (int iter = 0; iter < max_iters; ++iter) {
        int changed_assignments = 0;

        // 1. Assignment Step - Παραλληλοποιημένο
        #pragma omp parallel for reduction(+:changed_assignments)
        for (int i = 0; i < n; ++i) {
            const float* pt = data + static_cast<size_t>(i) * dim;
            float min_dist = std::numeric_limits<float>::max();
            int best_c = 0;

            for (int c = 0; c < effective_k; ++c) {
                const float* cent = centroids + static_cast<size_t>(c) * dim;
                float dist = squared_euclidean(pt, cent, dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_c = c;
                }
            }

            if (assignments[i] != best_c) {
                assignments[i] = best_c;
                changed_assignments++;
            }
        }

        // 2. Update Step (Παραμένει σειριακό λόγω αποφυγής race conditions στα shared arrays)
        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        for (int i = 0; i < n; ++i) {
            int c = assignments[i];
            counts[c]++;
            const float* pt = data + static_cast<size_t>(i) * dim;
            float* new_cent = new_centroids.data() + static_cast<size_t>(c) * dim;
            for (int d = 0; d < dim; ++d) {
                new_cent[d] += pt[d];
            }
        }

        for (int c = 0; c < effective_k; ++c) {
            float* cent = centroids + static_cast<size_t>(c) * dim;
            if (counts[c] > 0) {
                float inv_count = 1.0f / counts[c];
                const float* new_cent = new_centroids.data() + static_cast<size_t>(c) * dim;
                for (int d = 0; d < dim; ++d) {
                    cent[d] = new_cent[d] * inv_count;
                }
            } else {
                const float* src = data + static_cast<size_t>(indices[(iter + c) % n]) * dim;
                std::copy(src, src + dim, cent);
            }
        }

        if (iter > 0 && changed_assignments <= std::max(1, static_cast<int>(n * 0.001))) {
            break;
        }
    }
}

void IVFPQ::build(const std::vector<DatabaseImage>& database) {
    if (database.empty()) return;

    int num_vectors = static_cast<int>(database.size());
    vec_dim = static_cast<int>(database[0].feature_vector.size());

    if (vec_dim % m != 0) {
        std::cerr << "Σφάλμα: Η διάσταση K (" << vec_dim << ") δεν διαιρείται ακριβώς με το M=" << m << "\n";
        return;
    }
    sub_dim = vec_dim / m;

    // Fallback για τον αριθμό των clusters αν δεν δοθεί από τη main
    if (num_clusters <= 0) {
        num_clusters = static_cast<int>(std::ceil(std::pow(num_vectors, 0.25))); // Προτεινόμενο forum
    }
    num_clusters = std::min(num_clusters, num_vectors);

    inverted_lists.assign(num_clusters, std::vector<PQEncodedImage>());

    // Αντιγραφή όλων των διανυσμάτων σε έναν ενιαίο, 1D συνεχόμενο πίνακα
    std::vector<float> db_vectors_flat(static_cast<size_t>(num_vectors) * vec_dim);
    for (int i = 0; i < num_vectors; ++i) {
        std::copy(database[i].feature_vector.begin(),
                  database[i].feature_vector.end(),
                  db_vectors_flat.begin() + static_cast<size_t>(i) * vec_dim);
    }

    // 1. Coarse IVF Clustering σε τυχαίο υποσύνολο μεγέθους sqrt(n)
    int train_size = static_cast<int>(std::ceil(std::sqrt(num_vectors)));
    std::vector<float> train_vectors_flat(static_cast<size_t>(train_size) * vec_dim);
    
    std::vector<int> indices(num_vectors);
    for (int i = 0; i < num_vectors; ++i) indices[i] = i;
    
    std::mt19937 rng(seed);
    std::shuffle(indices.begin(), indices.end(), rng);
    
    for (int i = 0; i < train_size; ++i) {
        const float* src = db_vectors_flat.data() + static_cast<size_t>(indices[i]) * vec_dim;
        float* dst = train_vectors_flat.data() + static_cast<size_t>(i) * vec_dim;
        std::copy(src, src + vec_dim, dst);
    }

    ivf_centroids_flat.assign(static_cast<size_t>(num_clusters) * vec_dim, 0.0f);
    std::vector<int> dummy_train_labels;
    
    // Εκπαίδευση κέντρων ΜΟΝΟ στο δείγμα
    run_kmeans_flat(train_vectors_flat.data(), train_size, vec_dim, num_clusters, 40,
                    ivf_centroids_flat.data(), dummy_train_labels, seed);

    // 2. Ανάθεση όλων των σημείων της βάσης στα κέντρα για να βρούμε τα πραγματικά labels - Παραλληλοποιημένο
    std::vector<int> ivf_labels(num_vectors);
    #pragma omp parallel for
    for (int i = 0; i < num_vectors; ++i) {
        const float* pt = db_vectors_flat.data() + static_cast<size_t>(i) * vec_dim;
        float min_dist = std::numeric_limits<float>::max();
        int best_c = 0;

        for (int c = 0; c < num_clusters; ++c) {
            const float* cent = ivf_centroids_flat.data() + static_cast<size_t>(c) * vec_dim;
            float dist = squared_euclidean(pt, cent, vec_dim);
            if (dist < min_dist) {
                min_dist = dist;
                best_c = c;
            }
        }
        ivf_labels[i] = best_c;
    }

    // 3. Υπολογισμός Residuals για ΟΛΑ τα σημεία: r = x - c_ivf - Παραλληλοποιημένο
    std::vector<float> residuals_flat(static_cast<size_t>(num_vectors) * vec_dim);
    #pragma omp parallel for
    for (int i = 0; i < num_vectors; ++i) {
        int c = ivf_labels[i];
        const float* x = db_vectors_flat.data() + static_cast<size_t>(i) * vec_dim;
        const float* cent = ivf_centroids_flat.data() + static_cast<size_t>(c) * vec_dim;
        float* res = residuals_flat.data() + static_cast<size_t>(i) * vec_dim;
        for (int d = 0; d < vec_dim; ++d) {
            res[d] = x[d] - cent[d];
        }
    }

    // 4. Product Quantization σε κάθε υπο-χώρο
    pq_centroids_flat.assign(static_cast<size_t>(m) * k_pq * sub_dim, 0.0f);
    std::vector<float> sub_residuals_flat(static_cast<size_t>(num_vectors) * sub_dim);

    for (int part = 0; part < m; ++part) {
        for (int i = 0; i < num_vectors; ++i) {
            const float* src = residuals_flat.data() + static_cast<size_t>(i) * vec_dim + static_cast<size_t>(part) * sub_dim;
            float* dst = sub_residuals_flat.data() + static_cast<size_t>(i) * sub_dim;
            std::copy(src, src + sub_dim, dst);
        }

        float* part_centroids = pq_centroids_flat.data() + static_cast<size_t>(part) * k_pq * sub_dim;
        std::vector<int> dummy_labels;
        run_kmeans_flat(sub_residuals_flat.data(), num_vectors, sub_dim, k_pq, 30,
                        part_centroids, dummy_labels, seed + part + 1);
    }

    // 5. Κωδικοποίηση PQ και κατανομή στις ανεστραμμένες λίστες - Παραλληλοποιημένο
    #pragma omp parallel for
    for (int i = 0; i < num_vectors; ++i) {
        int cluster_idx = ivf_labels[i];
        std::vector<uint8_t> code(m);
        const float* pt_res = residuals_flat.data() + static_cast<size_t>(i) * vec_dim;

        for (int part = 0; part < m; ++part) {
            const float* r_sub = pt_res + static_cast<size_t>(part) * sub_dim;
            const float* part_centroids = pq_centroids_flat.data() + static_cast<size_t>(part) * k_pq * sub_dim;

            float min_dist = std::numeric_limits<float>::max();
            int best_k = 0;

            for (int k = 0; k < k_pq; ++k) {
                float dist = squared_euclidean(r_sub, part_centroids + static_cast<size_t>(k) * sub_dim, sub_dim);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_k = k;
                }
            }
            code[part] = static_cast<uint8_t>(best_k);
        }

        // Χρήση critical section για την αποφυγή race conditions κατά την εισαγωγή στη λίστα
        #pragma omp critical
        {
            inverted_lists[cluster_idx].push_back({&database[i], std::move(code)});
        }
    }

    // Προδέσμευση buffers αναζήτησης για αποφυγή heap allocations στο search()
    coarse_dist_buffer.resize(num_clusters);
    q_res_buffer.resize(vec_dim);
    dist_table_flat.resize(static_cast<size_t>(m) * k_pq);
}

// Η ΑΝΑΖΗΤΗΣΗ ΠΑΡΑΜΕΝΕΙ ΑΥΣΤΗΡΑ ΣΕΙΡΙΑΚΗ (Χωρίς OpenMP)
std::vector<std::string> IVFPQ::search(const std::vector<float>& query, int top_k) {
    if (query.size() != static_cast<size_t>(vec_dim)) return {};

    // 1. Υπολογισμός αποστάσεων από τα Coarse Centroids
    for (int i = 0; i < num_clusters; ++i) {
        const float* cent = ivf_centroids_flat.data() + static_cast<size_t>(i) * vec_dim;
        float dist = squared_euclidean(query.data(), cent, vec_dim);
        coarse_dist_buffer[i] = {dist, i};
    }

    int limit_probes = std::min(nprobe, num_clusters);
    std::partial_sort(coarse_dist_buffer.begin(),
                      coarse_dist_buffer.begin() + limit_probes,
                      coarse_dist_buffer.end());

    // Comparator για Max-Heap με tie-breaker για απόλυτη αναπαραγωγιμότητα
    auto comp = [](const std::pair<float, std::string>& a, const std::pair<float, std::string>& b) {
        if (std::abs(a.first - b.first) > 1e-6f) {
            return a.first < b.first; // Max-heap: το μεγαλύτερο στοιχείο στην κορυφή
        }
        return a.second < b.second;
    };

    std::priority_queue<std::pair<float, std::string>,
                        std::vector<std::pair<float, std::string>>,
                        decltype(comp)> max_heap(comp);

    // 2. ADC ανά επιλεγμένο cluster
    for (int probe = 0; probe < limit_probes; ++probe) {
        int cluster_idx = coarse_dist_buffer[probe].second;
        const float* cent = ivf_centroids_flat.data() + static_cast<size_t>(cluster_idx) * vec_dim;

        // Residual query: q_res = q - c_ivf
        for (int j = 0; j < vec_dim; ++j) {
            q_res_buffer[j] = query[j] - cent[j];
        }

        // Distance Lookup Table (m * k_pq)
        for (int part = 0; part < m; ++part) {
            const float* q_sub = q_res_buffer.data() + static_cast<size_t>(part) * sub_dim;
            const float* part_centroids = pq_centroids_flat.data() + static_cast<size_t>(part) * k_pq * sub_dim;
            float* table_row = dist_table_flat.data() + static_cast<size_t>(part) * k_pq;

            for (int k = 0; k < k_pq; ++k) {
                table_row[k] = squared_euclidean(q_sub, part_centroids + static_cast<size_t>(k) * sub_dim, sub_dim);
            }
        }

        // Σάρωση λίστας με άμεσο φιλτράρισμα μέσω του heap
        for (const auto& encoded_img : inverted_lists[cluster_idx]) {
            float dist = 0.0f;
            const uint8_t* code = encoded_img.pq_code.data();

            for (int part = 0; part < m; ++part) {
                dist += dist_table_flat[static_cast<size_t>(part) * k_pq + code[part]];
            }

            std::pair<float, std::string> candidate = {dist, encoded_img.img->id};

            if (static_cast<int>(max_heap.size()) < top_k) {
                max_heap.push(candidate);
            } else if (comp(candidate, max_heap.top())) {
                max_heap.pop();
                max_heap.push(candidate);
            }
        }
    }

    // 3. Εξαγωγή των top_k αποτελεσμάτων σε αύξουσα σειρά απόστασης
    int result_count = static_cast<int>(max_heap.size());
    std::vector<std::string> results(result_count);
    for (int i = result_count - 1; i >= 0; --i) {
        results[i] = max_heap.top().second;
        max_heap.pop();
    }

    return results;
}