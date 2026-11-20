#ifndef EVALUATION_HPP
#define EVALUATION_HPP

#include <string>
#include <vector>

// Δομή για τα αποτελέσματα ενός συγκεκριμένου ερωτήματος (query)
struct QueryResult {
    std::string query_id;
    std::vector<std::string> top_10_images;
    float recall_5;
    float recall_10;
    float ap_10;
    double search_time_ms;
};

// Υπολογίζει τις μετρικές (Recall@5, Recall@10, AP@10) για ένα ερώτημα
QueryResult evaluateQuery(const std::string& query_seq, const std::vector<std::string>& results, double time_ms);

// Γράφει τα συνολικά αποτελέσματα στο αρχείο εξόδου, σύμφωνα με τις προδιαγραφές
void writeOutput(const std::string& filename, const std::string& method_name, const std::vector<QueryResult>& all_results);

#endif