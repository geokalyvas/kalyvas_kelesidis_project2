#include <iostream>
#include <string>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <utility>
#include <unordered_map>
#include <random>
#include <opencv2/core/utility.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "utils.hpp"
#include "image_processing.hpp"
#include "search_methods.hpp"
#include "evaluation.hpp"
#include "geometry.hpp"
#include "lsh.hpp"
#include "hypercube.hpp"
#include "ivfflat.hpp"
#include "ivfpq.hpp"

namespace {
inline unsigned int makeCandidateSeed(int base_seed, size_t q_idx, size_t cand_idx) {
    unsigned int s = static_cast<unsigned int>(base_seed);
    unsigned int q = static_cast<unsigned int>(q_idx) * 2654435761u;
    unsigned int c = static_cast<unsigned int>(cand_idx) * 2246822519u;
    unsigned int h = s ^ q ^ c;
    h ^= (h >> 16);
    h *= 0x85ebca6bu;
    h ^= (h >> 13);
    h *= 0xc2b2ae35u;
    h ^= (h >> 16);
    return h;
}
} // namespace

int main(int argc, char* argv[]) {
    cv::setNumThreads(0);
    std::string hp_path, mir_path, split_file, query_set = "validation", output_file, method = "exact";
    int vocab = 0, S = 500, D = 0, seed = 1;

    // Παράμετροι μεθόδων 1ης εργασίας
    int lsh_k = 4, L = 5;
    float w = 0.05f;
    int kproj = 10, M_hyper = 500, probes = 10;
    int M_pq = 16;
    int kclusters = -1; // Υποχρεωτικό για ivfflat/ivfpq στη 2η εργασία
    int nprobe = 5;
    int nbits = 8;

    // Νέες παράμετροι 2ης εργασίας
    int C = 50;
    double rho = 0.8;
    double tau = 3.0;
    int T_max = 2000;
    double p_prob = 0.99;
    int adaptive = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-hp") == 0 && i + 1 < argc) hp_path = argv[++i];
        else if (strcmp(argv[i], "-mir") == 0 && i + 1 < argc) mir_path = argv[++i];
        else if (strcmp(argv[i], "-split") == 0 && i + 1 < argc) split_file = argv[++i];
        else if (strcmp(argv[i], "-vocab") == 0 && i + 1 < argc) vocab = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-S") == 0 && i + 1 < argc) S = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-D") == 0 && i + 1 < argc) D = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-set") == 0 && i + 1 < argc) query_set = argv[++i];
        else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) output_file = argv[++i];
        else if (strcmp(argv[i], "-seed") == 0 && i + 1 < argc) seed = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-exact") == 0) method = "exact";
        else if (strcmp(argv[i], "-lsh") == 0) method = "lsh";
        else if (strcmp(argv[i], "-k") == 0 && i + 1 < argc) lsh_k = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-L") == 0 && i + 1 < argc) L = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-w") == 0 && i + 1 < argc) w = std::stof(argv[++i]);
        else if (strcmp(argv[i], "-hypercube") == 0) method = "hypercube";
        else if (strcmp(argv[i], "-kproj") == 0 && i + 1 < argc) kproj = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-M") == 0 && i + 1 < argc) {
            int val = std::stoi(argv[++i]);
            M_hyper = val;
            M_pq = val;
        }
        else if (strcmp(argv[i], "-probes") == 0 && i + 1 < argc) probes = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-ivfflat") == 0) method = "ivfflat";
        else if (strcmp(argv[i], "-kclusters") == 0 && i + 1 < argc) kclusters = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-nprobe") == 0 && i + 1 < argc) nprobe = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-ivfpq") == 0) method = "ivfpq";
        else if (strcmp(argv[i], "-nbits") == 0 && i + 1 < argc) nbits = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-C") == 0 && i + 1 < argc) C = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-rho") == 0 && i + 1 < argc) rho = std::stod(argv[++i]);
        else if (strcmp(argv[i], "-tau") == 0 && i + 1 < argc) tau = std::stod(argv[++i]);
        else if (strcmp(argv[i], "-T") == 0 && i + 1 < argc) T_max = std::stoi(argv[++i]);
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) p_prob = std::stod(argv[++i]);
        else if (strcmp(argv[i], "-adaptive") == 0 && i + 1 < argc) adaptive = std::stoi(argv[++i]);
    }

    // Υποχρεωτικοί έλεγχοι παραμέτρων
    if (split_file.empty() || hp_path.empty() || vocab <= 0) {
        std::cerr << "Σφάλμα: Απαιτούνται οι παράμετροι -hp, -split και -vocab (> 0).\n";
        return 1;
    }
    if ((method == "ivfflat" || method == "ivfpq") && kclusters <= 0) {
        std::cerr << "Σφάλμα: Το -kclusters είναι υποχρεωτικό για " << method << " (> 0).\n";
        return 1;
    }
    if (C < 10) {
        std::cerr << "Σφάλμα: Η παράμετρος -C πρέπει να είναι >= 10.\n";
        return 1;
    }
    if (rho <= 0.0 || rho >= 1.0 || tau <= 0.0 || T_max <= 0 || p_prob <= 0.0 || p_prob >= 1.0) {
        std::cerr << "Σφάλμα: Μη έγκυρες τιμές για -rho, -tau, -T ή -p.\n";
        return 1;
    }

    DatasetSplit dataset = parseSplitFile(split_file);
    std::srand(static_cast<unsigned int>(seed));

    std::cout << "========================================================\n";
    std::cout << "      2η ΕΡΓΑΣΙΑ: ΓΕΩΜΕΤΡΙΚΗ ΕΠΑΛΗΘΕΥΣΗ (VERIFY)        \n";
    std::cout << "========================================================\n";
    std::cout << "  • Method   : " << method << " | Set: " << query_set << " | D=" << D << " | K=" << vocab << "\n";
    std::cout << "  • C=" << C << " | rho=" << rho << " | tau=" << tau
              << " | T=" << T_max << " | p=" << p_prob << " | adaptive=" << adaptive << " | seed=" << seed << "\n";
    std::cout << "========================================================\n";

    // 1. Κατασκευή οπτικού λεξιλογίου BoVW από το training set
    std::vector<float> vocabulary = buildVocabulary(hp_path, dataset, vocab, S, static_cast<unsigned int>(seed));
    if (vocabulary.empty()) return 1;

    std::vector<std::string> target_sequences = (query_set == "test") ? dataset.test : dataset.validation;

    // 2. Εξαγωγή SIFT & δημιουργία βάσης BoVW (115 HPatches + D έγκυρες MIRFlickr)
    std::cout << "\n--- Δημιουργία Βάσης Δεδομένων ---\n";
    std::vector<DatabaseImage> database;
    database.reserve(target_sequences.size() * 5 + static_cast<size_t>(std::max(0, D)));
    std::unordered_map<std::string, std::string> id_to_path;
    std::unordered_map<std::string, SIFTFeatures> sift_store;
    sift_store.reserve(target_sequences.size() * 6 + static_cast<size_t>(std::max(0, D)));

    std::vector<std::pair<std::string, std::string>> hp_query_items;
    hp_query_items.reserve(target_sequences.size());
    for (const auto& seq : target_sequences) {
        std::string qid = seq + "/1";
        std::string qpath = hp_path + "/" + seq + "/1.ppm";
        hp_query_items.emplace_back(qid, qpath);
        id_to_path[qid] = qpath;
    }

    std::vector<SIFTFeatures> hp_query_feats(hp_query_items.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t idx = 0; idx < hp_query_items.size(); ++idx) {
        hp_query_feats[idx] = extractSIFTFeatures(hp_query_items[idx].second);
    }
    for (size_t idx = 0; idx < hp_query_items.size(); ++idx) {
        sift_store[hp_query_items[idx].first] = std::move(hp_query_feats[idx]);
    }

    std::vector<std::pair<std::string, std::string>> hp_items;
    hp_items.reserve(target_sequences.size() * 5);
    for (const auto& seq : target_sequences) {
        for (int i = 2; i <= 6; ++i) {
            std::string id = seq + "/" + std::to_string(i);
            std::string path = hp_path + "/" + seq + "/" + std::to_string(i) + ".ppm";
            hp_items.emplace_back(id, path);
            id_to_path[id] = path;
        }
    }

    std::vector<SIFTFeatures> hp_cand_feats(hp_items.size());
    std::vector<DatabaseImage> hp_database(hp_items.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t idx = 0; idx < hp_items.size(); ++idx) {
        SIFTFeatures feat = extractSIFTFeatures(hp_items[idx].second);
        hp_database[idx].id = hp_items[idx].first;
        hp_database[idx].feature_vector = computeImageVectorFromDescriptors(
            feat.descriptors.data(), feat.num_descriptors, vocabulary, static_cast<size_t>(vocab)
        );
        hp_cand_feats[idx] = std::move(feat);
    }
    for (size_t idx = 0; idx < hp_items.size(); ++idx) {
        sift_store[hp_items[idx].first] = std::move(hp_cand_feats[idx]);
    }
    database.insert(database.end(), hp_database.begin(), hp_database.end());

    if (D > 0 && !mir_path.empty()) {
        std::cout << "Φόρτωση και υπολογισμός " << D << " έγκυρων εικόνων MIRFlickr...\n";
        int current_img_idx = 1;
        const int MAX_MIR_IMAGES = 25000;
        const int BATCH_SIZE = 512;

        while (static_cast<int>(database.size()) < static_cast<int>(hp_database.size()) + D && current_img_idx <= MAX_MIR_IMAGES) {
            int needed = (static_cast<int>(hp_database.size()) + D) - static_cast<int>(database.size());
            int batch_count = std::max(needed, BATCH_SIZE);
            if (current_img_idx + batch_count - 1 > MAX_MIR_IMAGES) {
                batch_count = MAX_MIR_IMAGES - current_img_idx + 1;
            }
            if (batch_count <= 0) break;

            std::vector<std::pair<std::string, std::string>> batch_items;
            batch_items.reserve(static_cast<size_t>(batch_count));
            for (int b = 0; b < batch_count; ++b) {
                std::string id = "im" + std::to_string(current_img_idx++) + ".jpg";
                std::string path = mir_path + "/" + id;
                batch_items.emplace_back(id, path);
            }

            std::vector<DatabaseImage> batch_results(static_cast<size_t>(batch_count));
            std::vector<bool> is_valid(static_cast<size_t>(batch_count), false);

            #pragma omp parallel for schedule(dynamic)
            for (int b = 0; b < batch_count; ++b) {
                std::vector<float> vec = computeImageVector(batch_items[static_cast<size_t>(b)].second, vocabulary, static_cast<size_t>(vocab));
                bool has_features = false;
                for (float val : vec) {
                    if (val > 0.0f) {
                        has_features = true;
                        break;
                    }
                }
                if (has_features) {
                    batch_results[static_cast<size_t>(b)].id = batch_items[static_cast<size_t>(b)].first;
                    batch_results[static_cast<size_t>(b)].feature_vector = std::move(vec);
                    is_valid[static_cast<size_t>(b)] = true;
                }
            }

            for (int b = 0; b < batch_count; ++b) {
                if (is_valid[static_cast<size_t>(b)]) {
                    id_to_path[batch_results[static_cast<size_t>(b)].id] = batch_items[static_cast<size_t>(b)].second;
                    database.push_back(std::move(batch_results[static_cast<size_t>(b)]));
                    if (static_cast<int>(database.size()) == static_cast<int>(hp_database.size()) + D) {
                        break;
                    }
                }
            }
        }

        if (static_cast<int>(database.size()) < static_cast<int>(hp_database.size()) + D) {
            std::cerr << "Reached end of MIRFlickr dataset (" << MAX_MIR_IMAGES
                      << "). Collected " << (database.size() - hp_database.size()) << " valid images.\n";
        }
    }

    std::cout << "Μέγεθος Βάσης: " << database.size() << " εικόνες.\n";

    // 3. Κατασκευή ευρετηρίου 1ου σταδίου
    LSH* lsh_index = nullptr;
    Hypercube* hc_index = nullptr;
    IVFFlat* ivf_index = nullptr;
    IVFPQ* ivfpq_index = nullptr;

    if (method == "lsh") {
        lsh_index = new LSH(vocab, L, lsh_k, w, seed);
        lsh_index->build(database);
    } else if (method == "hypercube") {
        hc_index = new Hypercube(vocab, kproj, w, M_hyper, probes, seed);
        hc_index->build(database);
    } else if (method == "ivfflat") {
        ivf_index = new IVFFlat(kclusters, nprobe, seed);
        ivf_index->build(database);
    } else if (method == "ivfpq") {
        ivfpq_index = new IVFPQ(kclusters, nprobe, M_pq, nbits, seed);
        ivfpq_index->build(database);
    }

    // 4. Εκτέλεση 1ου και 2ου σταδίου ανά query
    std::cout << "\n--- Εκτέλεση Ανάκτησης & Γεωμετρικής Επαλήθευσης ---\n";
    std::vector<QueryVerificationEval> all_evals;
    all_evals.reserve(target_sequences.size());

    for (size_t q_idx = 0; q_idx < target_sequences.size(); ++q_idx) {
        const std::string& seq = target_sequences[q_idx];
        std::string qid = seq + "/1";
        if (sift_store.find(qid) == sift_store.end()) {
            sift_store[qid] = extractSIFTFeatures(hp_path + "/" + seq + "/1.ppm");
        }
        const SIFTFeatures& query_sift = sift_store[qid];

        // Εκτός χρονομέτρησης: διάνυσμα BoVW του query από ήδη εξαγμένους descriptors
        std::vector<float> query_vec = computeImageVectorFromDescriptors(
            query_sift.descriptors.data(),
            query_sift.num_descriptors,
            vocabulary,
            static_cast<size_t>(vocab)
        );

        // --- ΣΤΑΔΙΟ 1: Ανάκτηση Top-C υποψηφίων (Χρονομέτρηση) ---
        auto t1_start = std::chrono::high_resolution_clock::now();
        std::vector<std::string> candidates;
        if (method == "exact") candidates = exactSearch(query_vec, database, C);
        else if (method == "lsh") candidates = lsh_index->search(query_vec, database, C);
        else if (method == "hypercube") candidates = hc_index->search(query_vec, database, C);
        else if (method == "ivfflat") candidates = ivf_index->search(query_vec, C);
        else if (method == "ivfpq") candidates = ivfpq_index->search(query_vec, C);
        auto t1_end = std::chrono::high_resolution_clock::now();
        double cand_time_ms = std::chrono::duration<double, std::milli>(t1_end - t1_start).count();

        // Εκτός χρονομέτρησης: φόρτωση SIFT δεδομένων για όσους υποψηφίους (π.χ. MIRFlickr) δεν είναι ήδη στη μνήμη
        std::vector<std::string> missing_ids;
        for (const auto& cid : candidates) {
            if (sift_store.find(cid) == sift_store.end() && id_to_path.find(cid) != id_to_path.end()) {
                missing_ids.push_back(cid);
            }
        }
        if (!missing_ids.empty()) {
            std::vector<SIFTFeatures> loaded(missing_ids.size());
            #pragma omp parallel for schedule(dynamic)
            for (size_t i = 0; i < missing_ids.size(); ++i) {
                loaded[i] = extractSIFTFeatures(id_to_path[missing_ids[i]]);
            }
            for (size_t i = 0; i < missing_ids.size(); ++i) {
                sift_store[missing_ids[i]] = std::move(loaded[i]);
            }
        }

        // --- ΣΤΑΔΙΟ 2: SIFT Matching, RANSAC & Επανακατάταξη (Χρονομέτρηση) ---
        auto t2_start = std::chrono::high_resolution_clock::now();

        std::vector<RankedCandidate> ranked_cands(candidates.size());
        std::vector<Eigen::Matrix3d> cand_H(candidates.size(), Eigen::Matrix3d::Zero());

        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < candidates.size(); ++i) {
            auto it = sift_store.find(candidates[i]);
            if (it == sift_store.end()) {
                ranked_cands[i].image_id = candidates[i];
                ranked_cands[i].orig_rank = static_cast<int>(i);
                ranked_cands[i].num_matches = 0;
                ranked_cands[i].valid_homography = false;
                ranked_cands[i].num_inliers = 0;
                ranked_cands[i].median_error = -1.0;
                continue;
            }
            const SIFTFeatures& cand_sift = it->second;
            std::mt19937 local_rng(makeCandidateSeed(seed, q_idx, i));
            std::vector<Match> matches = matchDescriptorsLowe(query_sift, cand_sift, rho);
            VerificationResult vr = runRansacHomography(
                matches,
                query_sift.width,
                query_sift.height,
                tau,
                T_max,
                p_prob,
                adaptive != 0,
                local_rng
            );

            ranked_cands[i].image_id = candidates[i];
            ranked_cands[i].orig_rank = static_cast<int>(i);
            ranked_cands[i].num_matches = vr.num_matches;
            ranked_cands[i].valid_homography = vr.valid;
            ranked_cands[i].num_inliers = vr.valid ? vr.num_inliers : 0;
            ranked_cands[i].median_error = vr.valid ? vr.median_error : -1.0;
            cand_H[i] = vr.H;
        }

        // Κατάταξη βάσει inliers (φθίνουσα) -> διάμεσο σφάλμα (αύξουσα) -> αρχική σειρά (αύξουσα)
        std::vector<RankedCandidate> after_ranked = ranked_cands;
        std::sort(after_ranked.begin(), after_ranked.end(), [](const RankedCandidate& a, const RankedCandidate& b) {
            if (a.num_inliers != b.num_inliers) {
                return a.num_inliers > b.num_inliers;
            }
            if (a.valid_homography && b.valid_homography && a.median_error != b.median_error) {
                return a.median_error < b.median_error;
            }
            return a.orig_rank < b.orig_rank;
        });

        auto t2_end = std::chrono::high_resolution_clock::now();
        double ver_time_ms = std::chrono::duration<double, std::milli>(t2_end - t2_start).count();

        // --- Αξιολόγηση εκτός χρονομέτρησης ---
        QueryVerificationEval qeval;
        qeval.query_id = seq;
        qeval.num_candidates = static_cast<int>(candidates.size());
        qeval.candidate_time_ms = cand_time_ms;
        qeval.verification_time_ms = ver_time_ms;

        // Top-10 Πριν
        size_t lim_before = std::min<size_t>(10, candidates.size());
        qeval.before_top10.assign(candidates.begin(), candidates.begin() + lim_before);
        qeval.before_metrics = computeRetrievalMetrics(seq, qeval.before_top10);

        // Top-10 Μετά (RANSAC Inliers)
        size_t lim_after = std::min<size_t>(10, after_ranked.size());
        qeval.after_top10.assign(after_ranked.begin(), after_ranked.begin() + lim_after);
        std::vector<std::string> after_ids;
        after_ids.reserve(lim_after);
        for (size_t i = 0; i < lim_after; ++i) after_ids.push_back(qeval.after_top10[i].image_id);
        qeval.after_metrics = computeRetrievalMetrics(seq, after_ids);

        // Top-10 βάσει πλήθους αποδεκτών SIFT matches (για σύγκριση στην Ενότητα VII)
        std::vector<RankedCandidate> matches_ranked = ranked_cands;
        std::sort(matches_ranked.begin(), matches_ranked.end(), [](const RankedCandidate& a, const RankedCandidate& b) {
            if (a.num_matches != b.num_matches) return a.num_matches > b.num_matches;
            return a.orig_rank < b.orig_rank;
        });
        std::vector<std::string> matches_ids;
        for (size_t i = 0; i < std::min<size_t>(10, matches_ranked.size()); ++i) {
            matches_ids.push_back(matches_ranked[i].image_id);
        }
        qeval.matches_metrics = computeRetrievalMetrics(seq, matches_ids);

        // Αξιολόγηση ακρίβειας ομογραφιών (Corner Error) μόνο για σχετικά ζεύγη εντός Top-C
        for (size_t i = 0; i < candidates.size(); ++i) {
            const std::string& cid = candidates[i];
            if (cid.rfind(seq + "/", 0) == 0 && ranked_cands[i].valid_homography) {
                std::string img_idx_str = cid.substr(seq.size() + 1); // "2" .. "6"
                std::string gt_path = hp_path + "/" + seq + "/H_1_" + img_idx_str;
                Eigen::Matrix3d H_gt;
                double corner_err = 0.0;
                if (loadGroundTruthHomography(gt_path, H_gt) &&
                    computeCornerError(cand_H[i], H_gt, query_sift.width, query_sift.height, corner_err)) {
                    qeval.valid_rel_homographies++;
                    qeval.valid_rel_corner_errors.push_back(corner_err);
                    if (corner_err < 5.0) {
                        qeval.accurate_rel_homographies_5px++;
                    }
                }
            }
        }

        all_evals.push_back(std::move(qeval));
    }

    delete lsh_index;
    delete hc_index;
    delete ivf_index;
    delete ivfpq_index;

    std::string method_name_formatted;
    if (method == "exact") method_name_formatted = "Exact Search";
    else if (method == "lsh") method_name_formatted = "LSH";
    else if (method == "hypercube") method_name_formatted = "Hypercube";
    else if (method == "ivfflat") method_name_formatted = "IVFFlat";
    else if (method == "ivfpq") method_name_formatted = "IVFPQ";

    writeVerificationOutput(output_file, method_name_formatted, C, all_evals);
    std::cout << "\nΗ γεωμετρική επαλήθευση ολοκληρώθηκε! Έλεγξε το " << (output_file.empty() ? "stdout" : output_file) << ".\n";
    return 0;
}