#include "evaluation.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <algorithm>

RetrievalMetrics computeRetrievalMetrics(
    const std::string& query_id,
    const std::vector<std::string>& ranked_ids
) {
    RetrievalMetrics m;
    int rel_5 = 0;
    int rel_10 = 0;
    double ap_sum = 0.0;
    int found = 0;

    const size_t limit = std::min<size_t>(10, ranked_ids.size());
    for (size_t i = 0; i < limit; ++i) {
        if (ranked_ids[i].rfind(query_id + "/", 0) == 0) {
            if (i < 5) rel_5++;
            rel_10++;
            found++;
            ap_sum += static_cast<double>(found) / static_cast<double>(i + 1);
        }
    }

    m.recall_5 = static_cast<double>(rel_5) / 5.0;
    m.recall_10 = static_cast<double>(rel_10) / 5.0;
    m.ap_10 = ap_sum / 5.0;
    return m;
}

struct CategoryStats {
    int count = 0;
    double b_r5 = 0.0, b_r10 = 0.0, b_ap10 = 0.0;
    double m_r5 = 0.0, m_r10 = 0.0, m_ap10 = 0.0;
    double a_r5 = 0.0, a_r10 = 0.0, a_ap10 = 0.0;
    double cand_ms = 0.0, ver_ms = 0.0;
    int valid_h = 0, acc_5px = 0;
    double sum_corner_err = 0.0;
    int corner_err_cnt = 0;

    void add(const QueryVerificationEval& q) {
        count++;
        b_r5 += q.before_metrics.recall_5;
        b_r10 += q.before_metrics.recall_10;
        b_ap10 += q.before_metrics.ap_10;

        m_r5 += q.matches_metrics.recall_5;
        m_r10 += q.matches_metrics.recall_10;
        m_ap10 += q.matches_metrics.ap_10;

        a_r5 += q.after_metrics.recall_5;
        a_r10 += q.after_metrics.recall_10;
        a_ap10 += q.after_metrics.ap_10;

        cand_ms += q.candidate_time_ms;
        ver_ms += q.verification_time_ms;

        valid_h += q.valid_rel_homographies;
        acc_5px += q.accurate_rel_homographies_5px;
        for (double e : q.valid_rel_corner_errors) {
            sum_corner_err += e;
            corner_err_cnt++;
        }
    }
};

void writeVerificationOutput(
    const std::string& filename,
    const std::string& method_name,
    int requested_C,
    const std::vector<QueryVerificationEval>& all_results
) {
    std::ostream* out = &std::cout;
    std::ofstream file_out;
    if (!filename.empty()) {
        file_out.open(filename);
        if (!file_out.is_open()) {
            std::cerr << "Σφάλμα: Αδυναμία ανοίγματος αρχείου εξόδου " << filename << "\n";
            return;
        }
        out = &file_out;
    }

    *out << method_name << "\n";

    CategoryStats all_st, illum_st, view_st;
    int queries_fewer_than_C = 0;

    for (const auto& q : all_results) {
        if (q.num_candidates < requested_C) {
            queries_fewer_than_C++;
        }

        *out << "Query: " << q.query_id << "\n";
        *out << "Candidates: " << q.num_candidates << "\n";

        for (size_t i = 0; i < q.before_top10.size(); ++i) {
            *out << "Before-Rank-" << (i + 1) << ": " << q.before_top10[i] << "\n";
        }

        for (size_t i = 0; i < q.after_top10.size(); ++i) {
            const auto& c = q.after_top10[i];
            *out << "After-Rank-" << (i + 1) << ": " << c.image_id << "\n";
            *out << "After-Inliers-" << (i + 1) << ": " << c.num_inliers << "\n";
            *out << "After-MedianError-" << (i + 1) << ": ";
            if (c.valid_homography && c.median_error >= 0.0) {
                *out << c.median_error << "\n";
            } else {
                *out << "NA\n";
            }
        }

        *out << "Before-Recall@5: " << q.before_metrics.recall_5 << "\n";
        *out << "Before-Recall@10: " << q.before_metrics.recall_10 << "\n";
        *out << "Before-AP@10: " << q.before_metrics.ap_10 << "\n";
        *out << "After-Recall@5: " << q.after_metrics.recall_5 << "\n";
        *out << "After-Recall@10: " << q.after_metrics.recall_10 << "\n";
        *out << "After-AP@10: " << q.after_metrics.ap_10 << "\n";

        all_st.add(q);
        if (q.query_id.rfind("i_", 0) == 0) {
            illum_st.add(q);
        } else if (q.query_id.rfind("v_", 0) == 0) {
            view_st.add(q);
        }
    }

    if (all_st.count > 0) {
        const double N = static_cast<double>(all_st.count);
        const double total_rel_pairs = N * 5.0; // 23 * 5 = 115

        const double avg_cand = all_st.cand_ms / N;
        const double avg_ver = all_st.ver_ms / N;

        *out << "\nMeanBeforeRecall@5: " << (all_st.b_r5 / N) << "\n";
        *out << "MeanBeforeRecall@10: " << (all_st.b_r10 / N) << "\n";
        *out << "MeanBeforeMAP@10: " << (all_st.b_ap10 / N) << "\n";
        *out << "MeanAfterRecall@5: " << (all_st.a_r5 / N) << "\n";
        *out << "MeanAfterRecall@10: " << (all_st.a_r10 / N) << "\n";
        *out << "MeanAfterMAP@10: " << (all_st.a_ap10 / N) << "\n";
        *out << "AverageCandidateTimeMs: " << avg_cand << "\n";
        *out << "AverageVerificationTimeMs: " << avg_ver << "\n";
        *out << "AverageTotalTimeMs: " << (avg_cand + avg_ver) << "\n";
        *out << "ValidHomographyRate: " << (static_cast<double>(all_st.valid_h) / total_rel_pairs) << "\n";
        *out << "AccurateHomographyRate5px: " << (static_cast<double>(all_st.acc_5px) / total_rel_pairs) << "\n";
        *out << "MeanCornerErrorPx: ";
        if (all_st.corner_err_cnt > 0) {
            *out << (all_st.sum_corner_err / static_cast<double>(all_st.corner_err_cnt)) << "\n";
        } else {
            *out << "NA\n";
        }

        // Πρόσθετη ανάλυση για την Ενότητα VII (SIFT matches baseline, Illumination vs Viewpoint, queries < C)
        *out << "\n--- Αναλυτικά Στατιστικά Πειραματικής Μελέτης ---\n";
        *out << "QueriesWithFewerThanCCandidates: " << queries_fewer_than_C << "\n";
        *out << "MeanMatchesOnlyRecall@5: " << (all_st.m_r5 / N) << "\n";
        *out << "MeanMatchesOnlyRecall@10: " << (all_st.m_r10 / N) << "\n";
        *out << "MeanMatchesOnlyMAP@10: " << (all_st.m_ap10 / N) << "\n";

        auto printCategory = [&](const std::string& label, const CategoryStats& st) {
            if (st.count == 0) return;
            double n_cat = static_cast<double>(st.count);
            double rel_cat = n_cat * 5.0;
            *out << "[" << label << "]\n";
            *out << "MeanBeforeRecall@5: " << (st.b_r5 / n_cat) << "\n";
            *out << "MeanBeforeRecall@10: " << (st.b_r10 / n_cat) << "\n";
            *out << "MeanBeforeMAP@10: " << (st.b_ap10 / n_cat) << "\n";
            *out << "MeanMatchesOnlyRecall@5: " << (st.m_r5 / n_cat) << "\n";
            *out << "MeanMatchesOnlyRecall@10: " << (st.m_r10 / n_cat) << "\n";
            *out << "MeanMatchesOnlyMAP@10: " << (st.m_ap10 / n_cat) << "\n";
            *out << "MeanAfterRecall@5: " << (st.a_r5 / n_cat) << "\n";
            *out << "MeanAfterRecall@10: " << (st.a_r10 / n_cat) << "\n";
            *out << "MeanAfterMAP@10: " << (st.a_ap10 / n_cat) << "\n";
            *out << "ValidHomographyRate: " << (static_cast<double>(st.valid_h) / rel_cat) << "\n";
            *out << "AccurateHomographyRate5px: " << (static_cast<double>(st.acc_5px) / rel_cat) << "\n";
            *out << "MeanCornerErrorPx: ";
            if (st.corner_err_cnt > 0) {
                *out << (st.sum_corner_err / static_cast<double>(st.corner_err_cnt)) << "\n";
            } else {
                *out << "NA\n";
            }
        };

        printCategory("Illumination", illum_st);
        printCategory("Viewpoint", view_st);
    }

    if (file_out.is_open()) file_out.close();
}