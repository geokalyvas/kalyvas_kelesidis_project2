#include "evaluation.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>

QueryResult evaluateQuery(const std::string& query_seq, const std::vector<std::string>& results, double time_ms) {
    QueryResult qr;
    qr.query_id = query_seq;
    qr.search_time_ms = time_ms;
    
    int relevant_count_5 = 0;
    int relevant_count_10 = 0;
    float ap_sum = 0.0f;
    int relevant_found = 0; // Το "m" στον τύπο του AP

    std::string target_prefix = query_seq + "/"; // π.χ. "i_autannes/"

    for (size_t i = 0; i < results.size() && i < 10; ++i) {
        qr.top_10_images.push_back(results[i]);
        
        // Αν το όνομα της εικόνας ξεκινάει με το prefix της ακολουθίας, είναι σχετική
        if (results[i].find(target_prefix) == 0) {
            if (i < 5) relevant_count_5++;
            relevant_count_10++;
            relevant_found++;
            
            // Υπολογισμός Average Precision: (τρέχον πλήθος σχετικών) / (τρέχουσα θέση στην κατάταξη)
            ap_sum += (float)relevant_found / (i + 1);
        }
    }

    // Διαίρεση με το 5 (επειδή υπάρχουν ακριβώς 5 σχετικές εικόνες για κάθε query)
    qr.recall_5 = (float)relevant_count_5 / 5.0f;
    qr.recall_10 = (float)relevant_count_10 / 5.0f;
    qr.ap_10 = ap_sum / 5.0f;

    return qr;
}

void writeOutput(const std::string& filename, const std::string& method_name, const std::vector<QueryResult>& all_results) {
    std::ostream* out;
    std::ofstream file_out;

    if (!filename.empty()) {
        file_out.open(filename);
        out = &file_out;
    } else {
        out = &std::cout;
        *out << "\n=== ΤΕΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ ===\n";
    }

    *out << method_name << "\n";
    
    // Αθροίσματα Συνολικά
    float sum_recall_5_all = 0.0f, sum_recall_10_all = 0.0f, sum_ap_10_all = 0.0f;
    double sum_time = 0.0;
    
    // Αθροίσματα Illumination (i_)
    float sum_recall_5_i = 0.0f, sum_recall_10_i = 0.0f, sum_ap_10_i = 0.0f;
    int count_i = 0;

    // Αθροίσματα Viewpoint (v_)
    float sum_recall_5_v = 0.0f, sum_recall_10_v = 0.0f, sum_ap_10_v = 0.0f;
    int count_v = 0;

    for (const auto& qr : all_results) {
        *out << "Query: " << qr.query_id << "\n";
        for (size_t i = 0; i < qr.top_10_images.size(); ++i) {
            *out << "Rank-" << i + 1 << ": " << qr.top_10_images[i] << "\n";
        }
        *out << "Recall@5: " << qr.recall_5 << "\n";
        *out << "Recall@10: " << qr.recall_10 << "\n";
        *out << "AP@10: " << qr.ap_10 << "\n";
        
        // Προσθήκη στα συνολικά
        sum_recall_5_all += qr.recall_5;
        sum_recall_10_all += qr.recall_10;
        sum_ap_10_all += qr.ap_10;
        sum_time += qr.search_time_ms;

        // Έλεγχος αν είναι Illumination ή Viewpoint
        if (qr.query_id.rfind("i_", 0) == 0) { // Αν ξεκινάει με 'i_'
            sum_recall_5_i += qr.recall_5;
            sum_recall_10_i += qr.recall_10;
            sum_ap_10_i += qr.ap_10;
            count_i++;
        } else if (qr.query_id.rfind("v_", 0) == 0) { // Αν ξεκινάει με 'v_'
            sum_recall_5_v += qr.recall_5;
            sum_recall_10_v += qr.recall_10;
            sum_ap_10_v += qr.ap_10;
            count_v++;
        }
    }

int N_all = all_results.size();
    if (N_all > 0) {
        *out << "\n--- Συνολικά Αποτελέσματα ---\n";
        *out << "Mean Recall@5: " << sum_recall_5_all / N_all << "\n";
        *out << "Mean Recall@10: " << sum_recall_10_all / N_all << "\n";
        *out << "mAP@10: " << sum_ap_10_all / N_all << "\n";
        *out << "Average query time: " << sum_time / N_all << " ms\n";
        
        *out << "\n--- Ανάλυση ανά κατηγορία ---\n";
        if (count_i > 0) {
            *out << "[Illumination]\n";
            *out << "Mean Recall@5: " << sum_recall_5_i / count_i << "\n";
            *out << "Mean Recall@10: " << sum_recall_10_i / count_i << "\n";
            *out << "mAP@10: " << sum_ap_10_i / count_i << "\n";
        }
        if (count_v > 0) {
            *out << "[Viewpoint]\n";
            *out << "Mean Recall@5: " << sum_recall_5_v / count_v << "\n";
            *out << "Mean Recall@10: " << sum_recall_10_v / count_v << "\n";
            *out << "mAP@10: " << sum_ap_10_v / count_v << "\n";
        }
    }
    
    if (file_out.is_open()) file_out.close();
}