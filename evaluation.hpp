#ifndef EVALUATION_HPP
#define EVALUATION_HPP

#include <string>
#include <vector>

struct RankedCandidate {
    std::string image_id;
    int orig_rank = 0;
    int num_matches = 0;
    int num_inliers = 0;
    bool valid_homography = false;
    double median_error = -1.0; // -1.0 -> NA
};

struct RetrievalMetrics {
    double recall_5 = 0.0;
    double recall_10 = 0.0;
    double ap_10 = 0.0;
};

struct QueryVerificationEval {
    std::string query_id;
    int num_candidates = 0;

    std::vector<std::string> before_top10;
    std::vector<RankedCandidate> after_top10;

    RetrievalMetrics before_metrics;
    RetrievalMetrics matches_metrics; // Για σύγκριση στην Ενότητα VII
    RetrievalMetrics after_metrics;

    double candidate_time_ms = 0.0;
    double verification_time_ms = 0.0;

    // Αξιολόγηση ομογραφιών για τα 5 σχετικά ζεύγη του query
    int valid_rel_homographies = 0;
    int accurate_rel_homographies_5px = 0;
    std::vector<double> valid_rel_corner_errors;
};

// Υπολογίζει Recall@5, Recall@10, AP@10 από λίστα IDs (έως 10 θέσεις, παρονομαστής πάντα 5)
RetrievalMetrics computeRetrievalMetrics(
    const std::string& query_id,
    const std::vector<std::string>& ranked_ids
);

// Γράφει το αρχείο εξόδου με την ακριβή μορφή της Ενότητας V + σύνοψη για Ενότητα VII
void writeVerificationOutput(
    const std::string& filename,
    const std::string& method_name,
    int requested_C,
    const std::vector<QueryVerificationEval>& all_results
);

#endif // EVALUATION_HPP