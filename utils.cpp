#include "utils.hpp"
#include <fstream>
#include <iostream>
#include <cstdlib>

DatasetSplit parseSplitFile(const std::string& filepath) {
    DatasetSplit split;
    std::ifstream file(filepath);
    
    if (!file.is_open()) {
        std::cerr << "Σφάλμα: Αδυναμία ανοίγματος του αρχείου " << filepath << "\n";
        exit(EXIT_FAILURE);
    }

    std::string sequence, set_name;
    // Διαβάζει το format: <sequence_name> <set_name>
    while (file >> sequence >> set_name) {
        if (set_name == "train") {
            split.train.push_back(sequence);
        } else if (set_name == "validation") {
            split.validation.push_back(sequence);
        } else if (set_name == "test") {
            split.test.push_back(sequence);
        }
    }
    
    file.close();
    return split;
}