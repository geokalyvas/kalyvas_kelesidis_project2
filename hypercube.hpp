#ifndef HYPERCUBE_HPP
#define HYPERCUBE_HPP

#include <vector>
#include <string>
#include <unordered_map>
#include <cstdint>
#include <random>
#include "search_methods.hpp"

class Hypercube {
private:
    int kproj; // d' - Διάσταση υπερκύβου
    float w;
    int M;
    int probes;
    int dim;   // K - μέγεθος λεξιλογίου
    int seed;

    // Διανύσματα προβολής και μετατοπίσεις
    std::vector<std::vector<float>> v; 
    std::vector<float> t;              

    // Γεννήτρια και πίνακας τυχαίας συνάρτησης f(h) -> {0,1}
    std::mt19937 f_gen;
    std::vector<std::unordered_map<int, int>> f_map;
    int get_f(int dim_idx, int h_val);

    // Ευρετήριο Υπερκύβου: Key = κορυφή (bitstring), Value = δείκτες (indices) στη βάση δεδομένων
    std::unordered_map<uint32_t, std::vector<size_t>> index;

    // Υπολογισμός κορυφής για ένα διάνυσμα
    uint32_t computeVertex(const std::vector<float>& vec);

    // Παραγωγή κορυφών κατά αύξουσα απόσταση Hamming
    std::vector<uint32_t> getProbingVertices(uint32_t start_vertex, int max_probes) const;

public:
    Hypercube(int dimensions, int kproj_val = 10, float w_val = 0.05f, int M_val = 500, int probes_val = 10, int seed_val = 1);
    
    void build(const std::vector<DatabaseImage>& database);
    std::vector<std::string> search(const std::vector<float>& query, const std::vector<DatabaseImage>& database, int top_k = 10);
};

#endif