#include "search_methods.hpp"
#include <queue>
#include <algorithm>

float squaredEuclideanDistance(const std::vector<float>& vec1, const std::vector<float>& vec2) {
    float sum = 0.0f;
    const size_t dim = vec1.size();
    for (size_t i = 0; i < dim; ++i) {
        float diff = vec1[i] - vec2[i];
        sum += diff * diff;
    }
    return sum;
}

std::vector<std::string> exactSearch(const std::vector<float>& query, 
                                    const std::vector<DatabaseImage>& database, 
                                    int top_k) {
    if (database.empty() || top_k <= 0) {
        return {};
    }

    // Στοιχείο του σωρού: (τετράγωνο απόστασης, δείκτης προς το id)
    // Χρησιμοποιούμε const std::string* για να αποφύγουμε αντιγραφές strings
    using HeapItem = std::pair<float, const std::string*>;

    // Max-Heap: Το στοιχείο με τη μεγαλύτερη απόσταση βρίσκεται στην κορυφή
    std::priority_queue<HeapItem> max_heap;

    for (const auto& db_img : database) {
        float dist_sq = squaredEuclideanDistance(query, db_img.feature_vector);

        if ((int)max_heap.size() < top_k) {
            max_heap.push({dist_sq, &db_img.id});
        } else if (dist_sq < max_heap.top().first) {
            max_heap.pop();
            max_heap.push({dist_sq, &db_img.id});
        }
    }

    // Εξαγωγή από το max-heap (βγαίνουν από τη μεγαλύτερη προς τη μικρότερη απόσταση)
    const int actual_k = static_cast<int>(max_heap.size());
    std::vector<std::string> results(actual_k);

    for (int i = actual_k - 1; i >= 0; --i) {
        results[i] = *max_heap.top().second;
        max_heap.pop();
    }

    return results;
}