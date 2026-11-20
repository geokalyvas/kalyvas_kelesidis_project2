#ifndef LSH_HPP
#define LSH_HPP

#include <vector>
#include <string>
#include <unordered_map>
#include <cstdint>
#include "search_methods.hpp"

class LSH {
private:
    int L;
    int k;
    float w;
    int dim;

    // Διανύσματα προβολής: a[L][k][dim], μετατοπίσεις: b[L][k]
    std::vector<std::vector<std::vector<float>>> a;
    std::vector<std::vector<float>> b;

    // Hash Tables: Key 64-bit ακέραιος, Value: Indices διανυσμάτων στη βάση δεδομένων
    std::vector<std::unordered_map<uint64_t, std::vector<uint32_t>>> hash_tables;

    // Υπολογισμός 64-bit hash key χωρίς string allocations (FNV-1a hash combination)
    uint64_t computeHash(const std::vector<float>& vec, int table_idx) const;

public:
    LSH(int dimensions, int L_val = 5, int k_val = 4, float w_val = 0.05, int seed = 1);

    void build(const std::vector<DatabaseImage>& database);

    std::vector<std::string> search(const std::vector<float>& query, 
                                    const std::vector<DatabaseImage>& database, 
                                    int top_k = 10);
};

#endif