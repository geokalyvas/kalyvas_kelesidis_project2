#ifndef SEARCH_METHODS_HPP
#define SEARCH_METHODS_HPP

#include <vector>
#include <string>

// Δομή που αντιπροσωπεύει μια εικόνα στη βάση δεδομένων
struct DatabaseImage {
    std::string id;                    // π.χ. "v_bird/2" ή "im123.jpg"
    std::vector<float> feature_vector; // Το διάνυσμα μεγέθους K
};

// Υπολογίζει το τετράγωνο της Ευκλείδειας απόστασης (αποφεύγει το sqrt)
float squaredEuclideanDistance(const std::vector<float>& vec1, const std::vector<float>& vec2);

// Εξαντλητική αναζήτηση (Exact Search)
// Επιστρέφει τα IDs των top_k πλησιέστερων εικόνων
std::vector<std::string> exactSearch(const std::vector<float>& query, 
                                    const std::vector<DatabaseImage>& database, 
                                    int top_k = 10);

#endif // SEARCH_METHODS_HPP