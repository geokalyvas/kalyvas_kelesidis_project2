#ifndef IMAGE_PROCESSING_HPP
#define IMAGE_PROCESSING_HPP

#include <string>
#include <vector>
#include <utility>
#include <cstddef>
#include "utils.hpp"

constexpr size_t SIFT_DIM = 128;

// Αποθηκευμένα SIFT δεδομένα μιας εικόνας (διαστάσεις, keypoints, descriptors)
struct SIFTFeatures {
    int width = 0;
    int height = 0;
    size_t num_descriptors = 0;
    std::vector<std::pair<double, double>> keypoints; // (x, y)
    std::vector<float> descriptors;                   // num_descriptors * 128
};

// Εξαγωγή μόνο SIFT descriptors (1η εργασία)
std::vector<float> extractSIFT(const std::string& image_path, size_t& num_descriptors);

// Εξαγωγή πλήρων SIFT keypoints, διαστάσεων και descriptors (2η εργασία)
SIFTFeatures extractSIFTFeatures(const std::string& image_path);

// Κατασκευή οπτικού λεξιλογίου BoVW (K-means στο training set)
std::vector<float> buildVocabulary(
    const std::string& hp_path, 
    const DatasetSplit& dataset, 
    int K, 
    int S, 
    unsigned int seed, 
    int max_iters = 50
);

// Υπολογισμός κανονικοποιημένου διανύσματος BoVW απευθείας από descriptors
std::vector<float> computeImageVectorFromDescriptors(
    const float* descriptors_data,
    size_t num_descriptors,
    const std::vector<float>& vocabulary,
    size_t K
);

// Μετατροπή εικόνας σε κανονικοποιημένο διάνυσμα BoVW (L1 norm = 1)
std::vector<float> computeImageVector(
    const std::string& image_path, 
    const std::vector<float>& vocabulary,
    size_t K
);

#endif // IMAGE_PROCESSING_HPP