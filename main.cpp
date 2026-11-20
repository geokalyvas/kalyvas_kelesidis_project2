#include <iostream>
#include <string>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "utils.hpp"
#include "image_processing.hpp"
#include "search_methods.hpp"
#include "evaluation.hpp"
#include "lsh.hpp"
#include "hypercube.hpp"
#include "ivfflat.hpp"
#include "ivfpq.hpp"

int main(int argc, char* argv[]) {

    #ifdef _OPENMP
    omp_set_num_threads(4);
    #endif
    std::string hp_path, mir_path, split_file, query_set = "validation", output_file, method = "exact";
    int vocab = 0, S = 500, D = 0, seed = 1;
    
    // Default Παράμετροι βάσει εκφώνησης
    int lsh_k = 4, L = 5; 
    float w = 0.05f;
    
    // Το -M το μοιράζονται Hypercube και IVFPQ
    int kproj = 10, M_hyper = 500, probes = 10; 
    int M_pq = 16; 
    
    int kclusters = 0; // Αφήνουμε τις κλάσεις να το υπολογίσουν δυναμικά αν δεν δοθεί όρισμα
    int nprobe = 5;
    int nbits = 8; 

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
    }

    if (split_file.empty()) return 1;
    DatasetSplit dataset = parseSplitFile(split_file);
    srand(seed);

    std::cout << "========================================================\n";
    std::cout << "               ΠΑΡΑΜΕΤΡΟΙ ΕΚΤΕΛΕΣΗΣ                     \n";
    std::cout << "========================================================\n";
    std::cout << " [Γενικά & Dataset]\n";
    std::cout << "  • Split File     : " << split_file << "\n";
    std::cout << "  • Query Set      : " << query_set << "\n";
    std::cout << "  • Output File    : " << (output_file.empty() ? "(none)" : output_file) << "\n";
    std::cout << "  • Random Seed    : " << seed << "\n";
    std::cout << "  • BoVW Vocab (K) : " << vocab << "\n";
    std::cout << "  • SIFT Limit (S) : " << S << " descriptors/image\n";
    std::cout << "  • Distractors (D): " << D << " (MIRFlickr)\n";
    std::cout << "--------------------------------------------------------\n";
    std::cout << " [Μέθοδος & Υπερπαράμετροι Ευρετηρίου]\n";
    std::cout << "  • Μέθοδος        : " << method << "\n";

    if (method == "exact") {
        std::cout << "  • Τύπος          : Εξαντλητική γραμμική αναζήτηση (Brute-force)\n";
    } 
    else if (method == "ivfflat") {
        std::cout << "  • nprobe         : " << nprobe << "\n";
        std::cout << "  • kclusters      : " << kclusters << "\n";
    } 
    else if (method == "ivfpq") {
        std::cout << "  • nprobe         : " << nprobe << "\n";
        std::cout << "  • Sub-vectors (M): " << M_pq << "\n";
        std::cout << "  • nbits          : " << nbits << " (Centroids per sub-space: " << (1 << nbits) << ")\n";
        std::cout << "  • kclusters      : " << kclusters << "\n";
    } 
    else if (method == "lsh") {
        std::cout << "  • Hash tables (L): " << L << "\n";
        std::cout << "  • Hash func (k)  : " << lsh_k << "\n";
        std::cout << "  • Window (w)     : " << w << "\n";
    } 
    else if (method == "hypercube") {
        std::cout << "  • Proj dim (k)   : " << kproj << "\n";
        std::cout << "  • Max items (M)  : " << M_hyper << "\n";
        std::cout << "  • Max probes     : " << probes << "\n";
        std::cout << "  • Window (w)     : " << w << "\n";
    }
    std::cout << "========================================================\n";

    if (!hp_path.empty() && !dataset.train.empty() && vocab > 0) {
        // Κατασκευή του Visual Vocabulary από το train set (flat vector K * 128)
        std::vector<float> vocabulary = buildVocabulary(hp_path, dataset, vocab, S, static_cast<unsigned int>(seed));

        std::vector<std::string> target_sequences = (query_set == "test") ? dataset.test : dataset.validation;

        std::cout << "\n--- Δημιουργία Βάσης Δεδομένων ---\n";
        std::vector<DatabaseImage> database;
        database.reserve(target_sequences.size() * 5 + D);

        // 1. Προετοιμασία HPatches εικόνων (εικόνες 2 έως 6 κάθε ακολουθίας)
        std::vector<std::pair<std::string, std::string>> hp_items;
        hp_items.reserve(target_sequences.size() * 5);
        for (const auto& seq : target_sequences) {
            for (int i = 2; i <= 6; ++i) {
                std::string id = seq + "/" + std::to_string(i);
                std::string path = hp_path + "/" + seq + "/" + std::to_string(i) + ".ppm"; 
                hp_items.emplace_back(id, path);
            }
        }

        std::vector<DatabaseImage> hp_database(hp_items.size());
        #pragma omp parallel for schedule(dynamic)
        for (size_t idx = 0; idx < hp_items.size(); ++idx) {
            hp_database[idx].id = hp_items[idx].first;
            hp_database[idx].feature_vector = computeImageVector(hp_items[idx].second, vocabulary, static_cast<size_t>(vocab));
        }
        database.insert(database.end(), hp_database.begin(), hp_database.end());

        // 2. Επεξεργασία MIRFlickr εικόνων με παράλληλη επεξεργασία σε batches
        if (D > 0 && !mir_path.empty()) {
            std::cout << "Φόρτωση και υπολογισμός " << D << " έγκυρων εικόνων MIRFlickr...\n";
            int current_img_idx = 1;
            const int MAX_MIR_IMAGES = 25000;
            const int BATCH_SIZE = 512;

            while ((int)database.size() < (int)hp_database.size() + D && current_img_idx <= MAX_MIR_IMAGES) {
                int needed = ((int)hp_database.size() + D) - (int)database.size();
                int batch_count = std::max(needed, BATCH_SIZE);

                if (current_img_idx + batch_count - 1 > MAX_MIR_IMAGES) {
                    batch_count = MAX_MIR_IMAGES - current_img_idx + 1;
                }
                if (batch_count <= 0) break;

                std::vector<std::pair<std::string, std::string>> batch_items;
                batch_items.reserve(batch_count);
                for (int b = 0; b < batch_count; ++b) {
                    std::string id = "im" + std::to_string(current_img_idx++) + ".jpg";
                    std::string path = mir_path + "/" + id;
                    batch_items.emplace_back(id, path);
                }

                std::vector<DatabaseImage> batch_results(batch_count);
                std::vector<bool> is_valid(batch_count, false);

                #pragma omp parallel for schedule(dynamic)
                for (int b = 0; b < batch_count; ++b) {
                    std::vector<float> vec = computeImageVector(batch_items[b].second, vocabulary, static_cast<size_t>(vocab));
                    
                    if (!vec.empty()) { 
                        batch_results[b].id = batch_items[b].first;
                        batch_results[b].feature_vector = std::move(vec);
                        is_valid[b] = true;
                    }
                }
                // Διατήρηση αυστηρής σειράς αύξοντος αριθμού
                for (int b = 0; b < batch_count; ++b) {
                    if (is_valid[b]) {
                        database.push_back(std::move(batch_results[b]));
                        if ((int)database.size() == (int)hp_database.size() + D) {
                            break;
                        }
                    }
                }
            }

            if ((int)database.size() < (int)hp_database.size() + D) {
                std::cerr << "Reached end of MIRFlickr dataset ("
                          << MAX_MIR_IMAGES << "). Collected "
                          << database.size() - hp_database.size() << " valid images.\n";
            }
        }

        std::cout << "Μέγεθος Βάσης: " << database.size() << " εικόνες.\n";

        // Αρχικοποίηση Ευρετηρίων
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
        }
        else if (method == "ivfflat") {
            ivf_index = new IVFFlat(kclusters, nprobe, seed); // Προστέθηκε το seed!
            ivf_index->build(database);
        } else if (method == "ivfpq") {
            std::cerr << "[Info] Κατασκευή IVFPQ ...\n";
            ivfpq_index = new IVFPQ(kclusters, nprobe, M_pq, nbits, seed);
            ivfpq_index->build(database);
        }

        std::cout << "\n--- Εκτέλεση Αναζήτησης για όλα τα Queries ---\n";
        std::vector<QueryResult> all_results;

        // Αυστηρά σειριακή εκτέλεση αναζήτησης ανά query
        for (const auto& seq : target_sequences) {
            std::string path = hp_path + "/" + seq + "/1.ppm"; 
            std::vector<float> query_vec = computeImageVector(path, vocabulary, static_cast<size_t>(vocab));
            
            auto start_time = std::chrono::high_resolution_clock::now();
            std::vector<std::string> results;
            
            if (method == "exact") results = exactSearch(query_vec, database, 10);
            else if (method == "lsh") results = lsh_index->search(query_vec, database, 10);
            else if (method == "hypercube") results = hc_index->search(query_vec, database, 10);
            else if (method == "ivfflat") results = ivf_index->search(query_vec, 10);
            else if (method == "ivfpq") results = ivfpq_index->search(query_vec, 10);
            
            auto end_time = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double, std::milli> duration = end_time - start_time;
            
            all_results.push_back(evaluateQuery(seq, results, duration.count()));
        }

        if (lsh_index) delete lsh_index;
        if (hc_index) delete hc_index;
        if (ivf_index) delete ivf_index;
        if (ivfpq_index) delete ivfpq_index;

        std::string method_name_formatted;
        if (method == "exact") method_name_formatted = "Exact Search";
        else if (method == "lsh") method_name_formatted = "LSH";
        else if (method == "hypercube") method_name_formatted = "Hypercube";
        else if (method == "ivfflat") method_name_formatted = "IVFFlat";
        else if (method == "ivfpq") method_name_formatted = "IVFPQ";

        writeOutput(output_file, method_name_formatted, all_results);
        std::cout << "\nΑξιολόγηση ολοκληρώθηκε! Έλεγξε το αρχείο εξόδου.\n";
    }

    return 0;
}