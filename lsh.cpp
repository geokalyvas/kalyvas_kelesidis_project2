#include "lsh.hpp"
#include <random>
#include <cmath>
#include <algorithm>
#include <unordered_set>

LSH::LSH(int dimensions, int L_val, int k_val, float w_val, int seed) 
    : L(L_val), k(k_val), w(w_val), dim(dimensions) {
    
    std::mt19937 gen(seed); 
    std::normal_distribution<float> d_norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> d_uni(0.0f, w);

    a.resize(L, std::vector<std::vector<float>>(k, std::vector<float>(dim)));
    b.resize(L, std::vector<float>(k));
    hash_tables.resize(L);

    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < k; ++j) {
            b[i][j] = d_uni(gen);
            for (int d = 0; d < dim; ++d) {
                a[i][j][d] = d_norm(gen);
            }
        }
    }
}

uint64_t LSH::computeHash(const std::vector<float>& vec, int table_idx) const {
    // 64-bit FNV-1a hash συνδυασμός των k τιμών χωρίς heap allocations
    uint64_t hash_val = 14695981039346656037ULL;
    const uint64_t fnv_prime = 1099511628211ULL;

    for (int j = 0; j < k; ++j) {
        float dot_product = 0.0f;
        const float* a_ptr = a[table_idx][j].data();
        const float* vec_ptr = vec.data();
        
        for (int d = 0; d < dim; ++d) {
            dot_product += vec_ptr[d] * a_ptr[d];
        }

        int32_t h_j = static_cast<int32_t>(std::floor((dot_product + b[table_idx][j]) / w));
        uint32_t u_val = static_cast<uint32_t>(h_j);

        hash_val ^= (u_val & 0xFF);
        hash_val *= fnv_prime;
        hash_val ^= ((u_val >> 8) & 0xFF);
        hash_val *= fnv_prime;
        hash_val ^= ((u_val >> 16) & 0xFF);
        hash_val *= fnv_prime;
        hash_val ^= ((u_val >> 24) & 0xFF);
        hash_val *= fnv_prime;
    }
    return hash_val;
}

void LSH::build(const std::vector<DatabaseImage>& database) {
    uint32_t n = static_cast<uint32_t>(database.size());
    for (uint32_t idx = 0; idx < n; ++idx) {
        for (int i = 0; i < L; ++i) {
            uint64_t key = computeHash(database[idx].feature_vector, i);
            hash_tables[i][key].push_back(idx);
        }
    }
}

std::vector<std::string> LSH::search(const std::vector<float>& query, 
                                    const std::vector<DatabaseImage>& database, 
                                    int top_k) {
    std::unordered_set<uint32_t> candidates;
    candidates.reserve(1024);

    for (int i = 0; i < L; ++i) {
        uint64_t key = computeHash(query, i);
        auto it = hash_tables[i].find(key);
        if (it != hash_tables[i].end()) {
            candidates.insert(it->second.begin(), it->second.end());
        }
    }

    if (candidates.empty()) return {};

    std::vector<std::pair<float, uint32_t>> distances;
    distances.reserve(candidates.size());

    for (uint32_t idx : candidates) {
        float dist = squaredEuclideanDistance(query, database[idx].feature_vector);
        distances.push_back({dist, idx});
    }

    int limit = std::min(top_k, static_cast<int>(distances.size()));
    std::partial_sort(distances.begin(), distances.begin() + limit, distances.end(),
                      [](const std::pair<float, uint32_t>& p1, const std::pair<float, uint32_t>& p2) {
                          return p1.first < p2.first;
                      });

    std::vector<std::string> results;
    results.reserve(limit);
    for (int i = 0; i < limit; ++i) {
        results.push_back(database[distances[i].second].id);
    }

    return results;
}