#ifndef GEOMETRY_HPP
#define GEOMETRY_HPP

#define EIGEN_DONT_PARALLELIZE
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <random>
#include "image_processing.hpp"

struct Point2D {
    double x;
    double y;
};

struct Match {
    Point2D p_q; // Σημείο στην εικόνα query Q
    Point2D p_c; // Σημείο στην υποψήφια εικόνα I
};

struct VerificationResult {
    bool valid = false;
    int num_matches = 0;
    int num_inliers = 0;
    double median_error = -1.0; // -1.0 όταν δεν υπάρχει έγκυρη ομογραφία (NA)
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
};

// Αντιστοίχιση SIFT descriptors με Ευκλείδεια απόσταση και κριτήριο Lowe (d1 < rho * d2)
std::vector<Match> matchDescriptorsLowe(
    const SIFTFeatures& query_feat,
    const SIFTFeatures& cand_feat,
    double rho
);

// Έλεγχος αν μια τετράδα αντιστοιχίσεων είναι εκφυλισμένη (επαναλαμβανόμενα, συνευθειακά, σχεδόν εκφυλισμένα)
bool isDegenerate4(const Point2D q[4], const Point2D c[4]);

// Έλεγχος αν οι 4 γωνίες της εικόνας query προβάλλονται σε πεπερασμένες συντεταγμένες
bool projectsCornersFinitely(const Eigen::Matrix3d& H, int img_width, int img_height);

// Έλεγχος εγκυρότητας ομογραφίας (πεπερασμένα στοιχεία, αριθμητική αντιστρεψιμότητα και πεπερασμένη προβολή γωνιών)
bool isValidHomography(const Eigen::Matrix3d& H, int query_width = -1, int query_height = -1);

// Υπολογισμός ομογραφίας με κανονικοποιημένο DLT και SVD (double precision)
bool computeNormalizedDLT(
    const std::vector<Point2D>& src,
    const std::vector<Point2D>& dst,
    Eigen::Matrix3d& H_out
);

// RANSAC εκτίμησης ομογραφίας (4-point sample, optional adaptive T, refit στα m inliers)
VerificationResult runRansacHomography(
    const std::vector<Match>& matches,
    int query_width,
    int query_height,
    double tau,
    int T_max,
    double p,
    bool adaptive,
    std::mt19937& rng
);

// Ανάγνωση ground-truth ομογραφίας H_1_j από το HPatches
bool loadGroundTruthHomography(const std::string& filepath, Eigen::Matrix3d& H_gt);

// Υπολογισμός μέσου corner error σε pixels της δεύτερης εικόνας
bool computeCornerError(
    const Eigen::Matrix3d& H_est,
    const Eigen::Matrix3d& H_gt,
    int img_width,
    int img_height,
    double& out_error
);

#endif // GEOMETRY_HPP