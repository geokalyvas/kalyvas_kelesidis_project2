#include "hypercube.hpp"
#include <cmath>
#include <algorithm>
#include <queue>

Hypercube::Hypercube(int dimensions, int kproj_val, float w_val, int M_val, int probes_val, int seed_val)
    : kproj(kproj_val), w(w_val), M(M_val), probes(probes_val), dim(dimensions), seed(seed_val), f_gen(seed_val) {
    
    std::mt19937 gen(seed_val);
    std::normal_distribution<float> d_norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> d_uni(0.0f, w);

    v.resize(kproj, std::vector<float>(dim));
    t.resize(kproj);
    f_map.resize(kproj);

    for (int i = 0; i < kproj; ++i) {
        t[i] = d_uni(gen);
        for (int d = 0; d < dim; ++d) {
            v[i][d] = d_norm(gen);
        }
    }
}

int Hypercube::get_f(int dim_idx, int h_val) {
    auto it = f_map[dim_idx].find(h_val);
    if (it == f_map[dim_idx].end()) {
        std::uniform_int_distribution<int> dist(0, 1);
        int bit = dist(f_gen);
        f_map[dim_idx][h_val] = bit;
        return bit;
    }
    return it->second;
}

uint32_t Hypercube::computeVertex(const std::vector<float>& vec) {
    uint32_t vertex = 0;
    for (int i = 0; i < kproj; ++i) {
        float dot_product = 0.0f;
        for (int d = 0; d < dim; ++d) {
            dot_product += vec[d] * v[i][d];
        }
        int h_val = static_cast<int>(std::floor((dot_product + t[i]) / w));
        int bit = get_f(i, h_val);
        vertex |= (static_cast<uint32_t>(bit) << i);
    }
    return vertex;
}

// Δημιουργία των κοντινότερων κορυφών με BFS αναστροφής bits χωρίς περιττές ταξινομήσεις
std::vector<uint32_t> Hypercube::getProbingVertices(uint32_t start_vertex, int max_probes) const {
    std::vector<uint32_t> result;
    result.reserve(max_probes);

    // Ουρά για αναζήτηση κατά πλάτος: ζεύγος (κορυφή, τελευταίο bit που ανεστράφη)
    std::queue<std::pair<uint32_t, int>> q;
    
    result.push_back(start_vertex);
    q.push({start_vertex, -1});

    while (!q.empty() && static_cast<int>(result.size()) < max_probes) {
        auto [curr_v, last_bit] = q.front();
        q.pop();

        for (int b = last_bit + 1; b < kproj; ++b) {
            uint32_t neighbor = curr_v ^ (1U << b);
            result.push_back(neighbor);
            if (static_cast<int>(result.size()) >= max_probes) {
                break;
            }
            q.push({neighbor, b});
        }
    }

    return result;
}

void Hypercube::build(const std::vector<DatabaseImage>& database) {
    index.clear();
    for (size_t i = 0; i < database.size(); ++i) {
        uint32_t vertex = computeVertex(database[i].feature_vector);
        index[vertex].push_back(i);
    }
}

std::vector<std::string> Hypercube::search(const std::vector<float>& query, const std::vector<DatabaseImage>& database, int top_k) {
    uint32_t query_vertex = computeVertex(query);
    std::vector<uint32_t> vertices_to_check = getProbingVertices(query_vertex, probes);

    std::vector<std::pair<float, std::string>> candidates;
    candidates.reserve(M);

    int points_checked = 0;

    // Συλλογή υποψηφίων και άμεσος υπολογισμός τετραγώνου απόστασης χωρίς σάρωση ολόκληρης της βάσης
    for (uint32_t v_curr : vertices_to_check) {
        if (points_checked >= M) break;

        auto it = index.find(v_curr);
        if (it != index.end()) {
            for (size_t img_idx : it->second) {
                if (points_checked >= M) break;
                
                // Υπολογισμός τετραγώνου ευκλείδειας απόστασης (αποφυγή περιττού std::sqrt)
                float dist = squaredEuclideanDistance(query, database[img_idx].feature_vector);
                candidates.push_back({dist, database[img_idx].id});
                points_checked++;
            }
        }
    }

    if (candidates.empty()) {
        return {};
    }

    int result_count = std::min(top_k, static_cast<int>(candidates.size()));
    std::partial_sort(candidates.begin(), candidates.begin() + result_count, candidates.end());

    std::vector<std::string> results;
    results.reserve(result_count);
    for (int i = 0; i < result_count; ++i) {
        results.push_back(candidates[i].second);
    }

    return results;
}