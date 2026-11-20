#ifndef IVFFLAT_HPP
#define IVFFLAT_HPP

#include <vector>
#include <string>
#include <cstddef>
#include "search_methods.hpp"

class IVFFlat {
private:
    int num_clusters;
    int nprobe;
    int random_seed;
    
    std::vector<std::vector<float>> centroids; 
    std::vector<std::vector<const DatabaseImage*>> inverted_lists;

    void runKMeans(const std::vector<const std::vector<float>*>& data, 
                   int k, 
                   int max_iters, 
                   std::vector<std::vector<float>>& out_centroids, 
                   std::vector<int>& out_labels);

    static float squaredDistance(const float* __restrict__ a, const float* __restrict__ b, size_t d);

public:
    IVFFlat(int clusters = 0, int probes = 5, int seed = 1);
    
    void build(const std::vector<DatabaseImage>& database);
    std::vector<std::string> search(const std::vector<float>& query, int top_k = 10);
};

#endif
