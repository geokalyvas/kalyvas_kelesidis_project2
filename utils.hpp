#ifndef UTILS_HPP
#define UTILS_HPP

#include <string>
#include <vector>

struct DatasetSplit {
    std::vector<std::string> train;
    std::vector<std::string> validation;
    std::vector<std::string> test;
};

// Διαβάζει το split.txt και επιστρέφει την παραπάνω δομή
DatasetSplit parseSplitFile(const std::string& filepath);

#endif