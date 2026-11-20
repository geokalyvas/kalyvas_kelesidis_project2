#ifndef IVFPQ_HPP
#define IVFPQ_HPP

#include <vector>
#include <string>
#include <cstdint>
#include "search_methods.hpp"

// Δομή για τα κβαντισμένα δεδομένα μιας εικόνας στη βάση
struct PQEncodedImage {
    const DatabaseImage* img;
    std::vector<uint8_t> pq_code; // M bytes (ένας δείκτης ανά υπο-διάνυσμα)
};

class IVFPQ {
private:
    int num_clusters; // kclusters (default: ceil(sqrt(n)))
    int nprobe;       // nprobe (default: 5)
    int m;            // M υπο-διανύσματα (default: 16)
    int nbits;        // nbits ανά υπο-χώρο (default: 8 -> 256 κέντρα)
    int k_pq;         // 2^nbits
    int seed;         // -seed παράμετρος
    int vec_dim;      // Διάσταση K
    int sub_dim;      // K / M

    // Coarse IVF centroids: επίπεδος πίνακας μεγέθους [num_clusters * vec_dim]
    std::vector<float> ivf_centroids_flat;

    // PQ centroids: επίπεδος πίνακας μεγέθους [m * k_pq * sub_dim]
    // Προσπέλαση: part * (k_pq * sub_dim) + k * sub_dim + d
    std::vector<float> pq_centroids_flat;

    // Ανεστραμμένες λίστες
    std::vector<std::vector<PQEncodedImage>> inverted_lists;

    // Επαναχρησιμοποιούμενοι buffers για το search (αποφυγή malloc ανά query)
    mutable std::vector<std::pair<float, int>> coarse_dist_buffer;
    mutable std::vector<float> q_res_buffer;
    mutable std::vector<float> dist_table_flat; // Μέγεθος m * k_pq

    // Αυτόνομη υλοποίηση k-means πάνω σε επίπεδο 1D buffer
    void run_kmeans_flat(const float* data,
                         int n,
                         int dim,
                         int k,
                         int max_iters,
                         float* centroids,
                         std::vector<int>& assignments,
                         int current_seed);

    // Βελτιστοποιημένη ευκλείδεια απόσταση με loop unrolling
    static inline float squared_euclidean(const float* a, const float* b, int dim);

public:
    IVFPQ(int clusters = -1, int nprobe_val = 5, int m_val = 16, int nbits_val = 8, int seed_val = 1);

    void build(const std::vector<DatabaseImage>& database);
    std::vector<std::string> search(const std::vector<float>& query, int top_k = 10);
};

#endif // IVFPQ_HPP