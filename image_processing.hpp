// --- image_processing.hpp ---
#ifndef IMAGE_PROCESSING_HPP
#define IMAGE_PROCESSING_HPP

#include <string>
#include <vector>
#include <cstddef>
#include "utils.hpp"

constexpr size_t SIFT_DIM = 128;

// Εξαγωγή SIFT descriptors εικόνας σε συνεχόμενη μνήμη
std::vector<float> extractSIFT(const std::string& image_path, size_t& num_descriptors);

// Υπολογισμός λεξιλογίου K κέντρων με K-means και τυχαία δειγματοληψία έως S descriptors ανά εικόνα
std::vector<float> buildVocabulary(
    const std::string& hp_path, 
    const DatasetSplit& dataset, 
    int K, 
    int S, 
    unsigned int seed, 
    int max_iters = 50
);

// Μετατροπή εικόνας σε κανονικοποιημένο διάνυσμα BoVW διάστασης K (L1 norm = 1)
std::vector<float> computeImageVector(
    const std::string& image_path, 
    const std::vector<float>& vocabulary,
    size_t K
);

#endif // IMAGE_PROCESSING_HPP