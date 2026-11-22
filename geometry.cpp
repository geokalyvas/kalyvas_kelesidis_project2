#include "geometry.hpp"
#include <cmath>
#include <algorithm>
#include <limits>
#include <fstream>

static double computeMedian(std::vector<double>& vals) {
    if (vals.empty()) return -1.0;
    size_t n = vals.size();
    size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double m1 = vals[mid];
    if (n % 2 == 1) {
        return m1;
    }
    double m2 = *std::max_element(vals.begin(), vals.begin() + mid);
    return 0.5 * (m1 + m2);
}

std::vector<Match> matchDescriptorsLowe(
    const SIFTFeatures& query_feat,
    const SIFTFeatures& cand_feat,
    double rho
) {
    std::vector<Match> matches;
    const size_t nq = query_feat.num_descriptors;
    const size_t nc = cand_feat.num_descriptors;
    if (nq == 0 || nc < 2) return matches;

    using RowMatXf = Eigen::Matrix<float, Eigen::Dynamic, static_cast<int>(SIFT_DIM), Eigen::RowMajor>;
    Eigen::Map<const RowMatXf> Q_mat(query_feat.descriptors.data(), static_cast<Eigen::Index>(nq), static_cast<Eigen::Index>(SIFT_DIM));
    Eigen::Map<const RowMatXf> C_mat(cand_feat.descriptors.data(), static_cast<Eigen::Index>(nc), static_cast<Eigen::Index>(SIFT_DIM));

    Eigen::VectorXf q_norm2 = Q_mat.rowwise().squaredNorm();
    Eigen::VectorXf c_norm2 = C_mat.rowwise().squaredNorm();

    const float rho_sq_f = static_cast<float>(rho * rho);
    const Eigen::Index BLOCK_SIZE = 256;
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> dots;

    matches.reserve(std::min(nq, nc) / 2);

    for (Eigen::Index r0 = 0; r0 < static_cast<Eigen::Index>(nq); r0 += BLOCK_SIZE) {
        Eigen::Index rows = std::min(BLOCK_SIZE, static_cast<Eigen::Index>(nq) - r0);
        dots.noalias() = Q_mat.middleRows(r0, rows) * C_mat.transpose();

        for (Eigen::Index i = 0; i < rows; ++i) {
            const float qn = q_norm2(r0 + i);
            const float* dot_row = dots.row(i).data();

            float best1 = std::numeric_limits<float>::max();
            float best2 = std::numeric_limits<float>::max();
            Eigen::Index best1_idx = -1;

            for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(nc); ++j) {
                float d2 = qn + c_norm2(j) - 2.0f * dot_row[j];
                if (d2 < best1) {
                    best2 = best1;
                    best1 = d2;
                    best1_idx = j;
                } else if (d2 < best2) {
                    best2 = d2;
                }
            }

            if (best1_idx >= 0 && std::isfinite(best1) && std::isfinite(best2)) {
                float d1_pos = std::max(0.0f, best1);
                float d2_pos = std::max(0.0f, best2);
                if (d1_pos < rho_sq_f * d2_pos) {
                    const auto& pq = query_feat.keypoints[static_cast<size_t>(r0 + i)];
                    const auto& pc = cand_feat.keypoints[static_cast<size_t>(best1_idx)];
                    matches.push_back({{pq.first, pq.second}, {pc.first, pc.second}});
                }
            }
        }
    }

    return matches;
}

bool isDegenerate4(const Point2D q[4], const Point2D c[4]) {
    const double DUP_DIST_SQ = 1e-6;
    const double MIN_AREA2 = 2.0;
    const double MIN_RATIO = 1e-2;

    // 0. Έλεγχος πεπερασμένων συντεταγμένων
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(q[i].x) || !std::isfinite(q[i].y) ||
            !std::isfinite(c[i].x) || !std::isfinite(c[i].y)) {
            return true;
        }
    }

    // 1. Έλεγχος επαναλαμβανόμενων σημείων και στις δύο εικόνες
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            double dqx = q[i].x - q[j].x, dqy = q[i].y - q[j].y;
            if (dqx * dqx + dqy * dqy < DUP_DIST_SQ) return true;
            double dcx = c[i].x - c[j].x, dcy = c[i].y - c[j].y;
            if (dcx * dcx + dcy * dcy < DUP_DIST_SQ) return true;
        }
    }

    // 2. Έλεγχος συνευθειακών τριάδων, σχεδόν εκφυλισμένων τετράδων & διατήρησης προσανατολισμού
    static const int triples[4][3] = {
        {0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}
    };

    for (int t = 0; t < 4; ++t) {
        int i0 = triples[t][0], i1 = triples[t][1], i2 = triples[t][2];

        double qabx = q[i1].x - q[i0].x, qaby = q[i1].y - q[i0].y;
        double qacx = q[i2].x - q[i0].x, qacy = q[i2].y - q[i0].y;
        double qbcx = q[i2].x - q[i1].x, qbcy = q[i2].y - q[i1].y;
        double q_cross = qabx * qacy - qaby * qacx;
        double q_area2 = std::abs(q_cross);
        double q_max_e2 = std::max({qabx * qabx + qaby * qaby, qacx * qacx + qacy * qacy, qbcx * qbcx + qbcy * qbcy});
        if (q_area2 < MIN_AREA2 || q_area2 < MIN_RATIO * q_max_e2) return true;

        double cabx = c[i1].x - c[i0].x, caby = c[i1].y - c[i0].y;
        double cacx = c[i2].x - c[i0].x, cacy = c[i2].y - c[i0].y;
        double cbcx = c[i2].x - c[i1].x, cbcy = c[i2].y - c[i1].y;
        double c_cross = cabx * cacy - caby * cacx;
        double c_area2 = std::abs(c_cross);
        double c_max_e2 = std::max({cabx * cabx + caby * caby, cacx * cacx + cacy * cacy, cbcx * cbcx + cbcy * cbcy});
        if (c_area2 < MIN_AREA2 || c_area2 < MIN_RATIO * c_max_e2) return true;

        // Απορρίπτει συστραμμένες (twisted) τετράδες όπου η ευθεία στο άπειρο τέμνει την τετράδα
        if ((q_cross > 0.0) != (c_cross > 0.0)) return true;
    }

    return false;
}

bool projectsCornersFinitely(const Eigen::Matrix3d& H, int img_width, int img_height) {
    if (img_width <= 1 || img_height <= 1) return false;

    const double W = static_cast<double>(img_width - 1);
    const double H_dim = static_cast<double>(img_height - 1);
    const Point2D corners[4] = {
        {0.0, 0.0},
        {W,   0.0},
        {W,   H_dim},
        {0.0, H_dim}
    };

    for (int i = 0; i < 4; ++i) {
        const double x = corners[i].x;
        const double y = corners[i].y;
        const double denom = H(2, 0) * x + H(2, 1) * y + H(2, 2);
        if (!std::isfinite(denom) || std::abs(denom) < 1e-9) {
            return false;
        }
        const double px = (H(0, 0) * x + H(0, 1) * y + H(0, 2)) / denom;
        const double py = (H(1, 0) * x + H(1, 1) * y + H(1, 2)) / denom;
        if (!std::isfinite(px) || !std::isfinite(py)) {
            return false;
        }
    }
    return true;
}

bool isValidHomography(const Eigen::Matrix3d& H, int query_width, int query_height) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(H(r, c))) return false;
        }
    }

    double fnorm = H.norm();
    if (!std::isfinite(fnorm) || fnorm < 1e-12) return false;

    Eigen::Matrix3d H_unit = H / fnorm;
    double det = std::abs(H_unit.determinant());
    if (!std::isfinite(det) || det < 1e-14) return false;

    if (query_width > 0 && query_height > 0) {
        if (!projectsCornersFinitely(H, query_width, query_height)) {
            return false;
        }
    }

    return true;
}

// Γρήγορο, stack-allocated 4-point κανονικοποιημένο DLT για τον εσωτερικό βρόχο RANSAC
static bool computeNormalizedDLT4(
    const Point2D src[4],
    const Point2D dst[4],
    Eigen::Matrix3d& H_out
) {
    double smx = 0.25 * (src[0].x + src[1].x + src[2].x + src[3].x);
    double smy = 0.25 * (src[0].y + src[1].y + src[2].y + src[3].y);
    double dmx = 0.25 * (dst[0].x + dst[1].x + dst[2].x + dst[3].x);
    double dmy = 0.25 * (dst[0].y + dst[1].y + dst[2].y + dst[3].y);

    double s_dist = 0.0, d_dist = 0.0;
    for (int i = 0; i < 4; ++i) {
        s_dist += std::hypot(src[i].x - smx, src[i].y - smy);
        d_dist += std::hypot(dst[i].x - dmx, dst[i].y - dmy);
    }
    s_dist *= 0.25;
    d_dist *= 0.25;
    if (!std::isfinite(s_dist) || s_dist < 1e-9 || !std::isfinite(d_dist) || d_dist < 1e-9) {
        return false;
    }

    const double s_scale = std::sqrt(2.0) / s_dist;
    const double d_scale = std::sqrt(2.0) / d_dist;
    const double d_inv_scale = 1.0 / d_scale;

    Eigen::Matrix<double, 8, 9> A;
    for (int i = 0; i < 4; ++i) {
        const double x = s_scale * (src[i].x - smx);
        const double y = s_scale * (src[i].y - smy);
        const double u = d_scale * (dst[i].x - dmx);
        const double v = d_scale * (dst[i].y - dmy);

        const int r = 2 * i;
        A(r, 0) = -x;  A(r, 1) = -y;  A(r, 2) = -1.0;
        A(r, 3) = 0.0; A(r, 4) = 0.0; A(r, 5) = 0.0;
        A(r, 6) = u * x; A(r, 7) = u * y; A(r, 8) = u;

        A(r + 1, 0) = 0.0; A(r + 1, 1) = 0.0; A(r + 1, 2) = 0.0;
        A(r + 1, 3) = -x;  A(r + 1, 4) = -y;  A(r + 1, 5) = -1.0;
        A(r + 1, 6) = v * x; A(r + 1, 7) = v * y; A(r + 1, 8) = v;
    }

    Eigen::JacobiSVD<Eigen::Matrix<double, 8, 9>> svd(A, Eigen::ComputeFullV);
    const auto h = svd.matrixV().col(8);

    Eigen::Matrix3d H_n;
    H_n << h(0), h(1), h(2),
           h(3), h(4), h(5),
           h(6), h(7), h(8);

    double hn_norm = H_n.norm();
    if (!std::isfinite(hn_norm) || hn_norm < 1e-12) return false;
    Eigen::Matrix3d H_n_unit = H_n / hn_norm;
    double det_hn = std::abs(H_n_unit.determinant());
    if (!std::isfinite(det_hn) || det_hn < 1e-6) return false;

    Eigen::Matrix3d T, Tp_inv;
    T << s_scale, 0.0,     -s_scale * smx,
         0.0,     s_scale, -s_scale * smy,
         0.0,     0.0,      1.0;

    Tp_inv << d_inv_scale, 0.0,         dmx,
              0.0,         d_inv_scale, dmy,
              0.0,         0.0,         1.0;

    Eigen::Matrix3d H = Tp_inv * H_n * T;
    if (std::abs(H(2, 2)) > 1e-12) {
        H /= H(2, 2);
    } else {
        double nrm = H.norm();
        if (!std::isfinite(nrm) || nrm < 1e-12) return false;
        H /= nrm;
    }

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(H(r, c))) return false;
        }
    }

    // Έλεγχος συνοχής προσήμου παρονομαστή (cheirality) στα 4 σημεία δείγματος
    double w0 = H(2, 0) * src[0].x + H(2, 1) * src[0].y + H(2, 2);
    if (!std::isfinite(w0) || std::abs(w0) < 1e-9) return false;
    if (w0 < 0.0) H = -H;

    for (int i = 0; i < 4; ++i) {
        double wi = H(2, 0) * src[i].x + H(2, 1) * src[i].y + H(2, 2);
        if (!std::isfinite(wi) || wi <= 1e-9) return false;
    }

    H_out = H;
    return true;
}

static bool computeNormalization(
    const std::vector<Point2D>& pts,
    Eigen::Matrix3d& T,
    Eigen::Matrix3d& T_inv,
    std::vector<Point2D>& norm_pts
) {
    const size_t n = pts.size();
    if (n < 4) return false;

    double mx = 0.0, my = 0.0;
    for (const auto& pt : pts) {
        mx += pt.x;
        my += pt.y;
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);

    double mean_dist = 0.0;
    for (const auto& pt : pts) {
        mean_dist += std::hypot(pt.x - mx, pt.y - my);
    }
    mean_dist /= static_cast<double>(n);

    if (!std::isfinite(mean_dist) || mean_dist < 1e-9) {
        return false;
    }

    const double scale = std::sqrt(2.0) / mean_dist;
    const double inv_scale = 1.0 / scale;

    T << scale, 0.0,   -scale * mx,
         0.0,   scale, -scale * my,
         0.0,   0.0,    1.0;

    T_inv << inv_scale, 0.0,       mx,
             0.0,       inv_scale, my,
             0.0,       0.0,       1.0;

    norm_pts.resize(n);
    for (size_t i = 0; i < n; ++i) {
        norm_pts[i].x = scale * (pts[i].x - mx);
        norm_pts[i].y = scale * (pts[i].y - my);
    }
    return true;
}

bool computeNormalizedDLT(
    const std::vector<Point2D>& src,
    const std::vector<Point2D>& dst,
    Eigen::Matrix3d& H_out
) {
    const size_t k = src.size();
    if (k < 4 || dst.size() != k) return false;

    Eigen::Matrix3d T, T_inv, Tp, Tp_inv;
    std::vector<Point2D> src_n, dst_n;

    if (!computeNormalization(src, T, T_inv, src_n)) return false;
    if (!computeNormalization(dst, Tp, Tp_inv, dst_n)) return false;

    Eigen::MatrixXd A(static_cast<Eigen::Index>(2 * k), 9);
    for (size_t i = 0; i < k; ++i) {
        const double x = src_n[i].x;
        const double y = src_n[i].y;
        const double u = dst_n[i].x;
        const double v = dst_n[i].y;

        const Eigen::Index r = static_cast<Eigen::Index>(2 * i);
        A(r, 0) = -x;  A(r, 1) = -y;  A(r, 2) = -1.0;
        A(r, 3) = 0.0; A(r, 4) = 0.0; A(r, 5) = 0.0;
        A(r, 6) = u * x; A(r, 7) = u * y; A(r, 8) = u;

        A(r + 1, 0) = 0.0; A(r + 1, 1) = 0.0; A(r + 1, 2) = 0.0;
        A(r + 1, 3) = -x;  A(r + 1, 4) = -y;  A(r + 1, 5) = -1.0;
        A(r + 1, 6) = v * x; A(r + 1, 7) = v * y; A(r + 1, 8) = v;
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    Eigen::Matrix<double, 9, 1> h = svd.matrixV().col(8);

    Eigen::Matrix3d H_n;
    H_n << h(0), h(1), h(2),
           h(3), h(4), h(5),
           h(6), h(7), h(8);

    Eigen::JacobiSVD<Eigen::Matrix3d> svd_hn(H_n);
    const auto& sv_hn = svd_hn.singularValues();
    if (!std::isfinite(sv_hn(0)) || !std::isfinite(sv_hn(2)) || sv_hn(2) < 1e-10 || (sv_hn(0) / sv_hn(2)) > 1e7) {
        return false;
    }

    Eigen::Matrix3d H = Tp_inv * H_n * T;
    if (std::abs(H(2, 2)) > 1e-12) {
        H /= H(2, 2);
    } else {
        double nrm = H.norm();
        if (!std::isfinite(nrm) || nrm < 1e-12) return false;
        H /= nrm;
    }

    if (!isValidHomography(H)) return false;

    // Προσανατολισμός ώστε η πλειοψηφία των σημείων να έχει w > 0
    int pos_cnt = 0;
    for (size_t i = 0; i < k; ++i) {
        if (H(2, 0) * src[i].x + H(2, 1) * src[i].y + H(2, 2) > 0.0) pos_cnt++;
    }
    if (pos_cnt < static_cast<int>(k) / 2) {
        H = -H;
    }

    H_out = H;
    return true;
}

static int countHomographyInliersFast(
    const Eigen::Matrix3d& H,
    const std::vector<Match>& matches,
    double tau_sq,
    int min_required
) {
    const double h00 = H(0, 0), h01 = H(0, 1), h02 = H(0, 2);
    const double h10 = H(1, 0), h11 = H(1, 1), h12 = H(1, 2);
    const double h20 = H(2, 0), h21 = H(2, 1), h22 = H(2, 2);

    const int M = static_cast<int>(matches.size());
    int count = 0;

    for (int i = 0; i < M; ++i) {
        if (count + (M - i) < min_required) {
            return -1;
        }

        const double x = matches[i].p_q.x;
        const double y = matches[i].p_q.y;

        const double denom = h20 * x + h21 * y + h22;
        if (denom <= 1e-9 || !std::isfinite(denom)) continue;

        const double inv_d = 1.0 / denom;
        const double px = (h00 * x + h01 * y + h02) * inv_d;
        const double py = (h10 * x + h11 * y + h12) * inv_d;
        if (!std::isfinite(px) || !std::isfinite(py)) continue;

        const double dx = matches[i].p_c.x - px;
        const double dy = matches[i].p_c.y - py;
        if (dx * dx + dy * dy < tau_sq) {
            ++count;
        }
    }
    return count;
}

static void evaluateHomographyInliers(
    const Eigen::Matrix3d& H,
    const std::vector<Match>& matches,
    double tau_sq,
    std::vector<int>& out_indices,
    std::vector<double>& out_errors
) {
    out_indices.clear();
    out_errors.clear();

    const double h00 = H(0, 0), h01 = H(0, 1), h02 = H(0, 2);
    const double h10 = H(1, 0), h11 = H(1, 1), h12 = H(1, 2);
    const double h20 = H(2, 0), h21 = H(2, 1), h22 = H(2, 2);

    const int M = static_cast<int>(matches.size());
    for (int i = 0; i < M; ++i) {
        const double x = matches[i].p_q.x;
        const double y = matches[i].p_q.y;

        const double denom = h20 * x + h21 * y + h22;
        if (denom <= 1e-9 || !std::isfinite(denom)) continue;

        const double inv_d = 1.0 / denom;
        const double px = (h00 * x + h01 * y + h02) * inv_d;
        const double py = (h10 * x + h11 * y + h12) * inv_d;
        if (!std::isfinite(px) || !std::isfinite(py)) continue;

        const double dx = matches[i].p_c.x - px;
        const double dy = matches[i].p_c.y - py;
        const double err_sq = dx * dx + dy * dy;

        if (err_sq < tau_sq) {
            out_indices.push_back(i);
            out_errors.push_back(std::sqrt(err_sq));
        }
    }
}

VerificationResult runRansacHomography(
    const std::vector<Match>& matches,
    int query_width,
    int query_height,
    double tau,
    int T_max,
    double p,
    bool adaptive,
    std::mt19937& rng
) {
    VerificationResult res;
    const int M = static_cast<int>(matches.size());
    res.num_matches = M;
    if (M < 4 || T_max <= 0) {
        return res;
    }

    const double tau_sq = tau * tau;
    std::uniform_int_distribution<int> dist(0, M - 1);

    int current_Tmax = T_max;
    bool found_best = false;
    int best_count = 0;
    double best_median = std::numeric_limits<double>::max();
    std::vector<int> best_inliers;
    Eigen::Matrix3d best_H = Eigen::Matrix3d::Zero();

    std::vector<int> cur_inliers;
    std::vector<double> cur_errors;
    cur_inliers.reserve(M);
    cur_errors.reserve(M);

    for (int iter = 0; iter < current_Tmax; ++iter) {
        int idx[4];
        for (int s = 0; s < 4; ++s) {
            int candidate;
            bool dup;
            do {
                candidate = dist(rng);
                dup = false;
                for (int prev = 0; prev < s; ++prev) {
                    if (idx[prev] == candidate) {
                        dup = true;
                        break;
                    }
                }
            } while (dup);
            idx[s] = candidate;
        }

        Point2D q4[4], c4[4];
        for (int s = 0; s < 4; ++s) {
            q4[s] = matches[idx[s]].p_q;
            c4[s] = matches[idx[s]].p_c;
        }

        if (isDegenerate4(q4, c4)) {
            continue;
        }

        Eigen::Matrix3d H;
        if (!computeNormalizedDLT4(q4, c4, H)) {
            continue;
        }

        int min_req = std::max(4, best_count);
        int fast_cnt = countHomographyInliersFast(H, matches, tau_sq, min_req);
        if (fast_cnt < min_req) {
            continue;
        }

        evaluateHomographyInliers(H, matches, tau_sq, cur_inliers, cur_errors);
        int cnt = static_cast<int>(cur_inliers.size());
        if (cnt < 4) {
            continue;
        }

        if (!found_best || cnt > best_count) {
            double med = computeMedian(cur_errors);
            found_best = true;
            best_count = cnt;
            best_median = med;
            best_inliers = cur_inliers;
            best_H = H;

            if (adaptive) {
                double w_hat = static_cast<double>(best_count) / static_cast<double>(M);
                if (w_hat >= 1.0 - 1e-12) {
                    current_Tmax = std::min(current_Tmax, 1);
                } else if (w_hat > 0.0) {
                    double w4 = w_hat * w_hat * w_hat * w_hat;
                    if (w4 >= 1.0 - 1e-12) {
                        current_Tmax = std::min(current_Tmax, 1);
                    } else if (w4 > 0.0) {
                        double denom = std::log(1.0 - w4);
                        if (denom < 0.0) {
                            double t_new_d = std::log(1.0 - p) / denom;
                            if (std::isfinite(t_new_d) && t_new_d < static_cast<double>(current_Tmax)) {
                                int t_new = std::max(1, static_cast<int>(std::ceil(t_new_d)));
                                current_Tmax = std::min(current_Tmax, t_new);
                            }
                        }
                    }
                }
            }
        } else if (cnt == best_count) {
            double med = computeMedian(cur_errors);
            if (med < best_median) {
                best_median = med;
                best_inliers = cur_inliers;
                best_H = H;
            }
        }
    }

    if (!found_best || static_cast<int>(best_inliers.size()) < 4) {
        return res;
    }

    // Επανεκτίμηση (refit) χρησιμοποιώντας ΜΟΝΟ τα m inliers της καλύτερης υπόθεσης
    const size_t m = best_inliers.size();
    std::vector<Point2D> refit_src(m), refit_dst(m);
    for (size_t i = 0; i < m; ++i) {
        refit_src[i] = matches[best_inliers[i]].p_q;
        refit_dst[i] = matches[best_inliers[i]].p_c;
    }

    Eigen::Matrix3d H_refit;
    if (computeNormalizedDLT(refit_src, refit_dst, H_refit) &&
        isValidHomography(H_refit, query_width, query_height)) {
        evaluateHomographyInliers(H_refit, matches, tau_sq, cur_inliers, cur_errors);
        if (static_cast<int>(cur_inliers.size()) >= 4) {
            res.valid = true;
            res.num_inliers = static_cast<int>(cur_inliers.size());
            res.median_error = computeMedian(cur_errors);
            res.H = H_refit;
            return res;
        }
    }

    if (isValidHomography(best_H, query_width, query_height)) {
        res.valid = true;
        res.num_inliers = best_count;
        res.median_error = best_median;
        res.H = best_H;
    }
    return res;
}

bool loadGroundTruthHomography(const std::string& filepath, Eigen::Matrix3d& H_gt) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        return false;
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!(file >> H_gt(r, c)) || !std::isfinite(H_gt(r, c))) {
                return false;
            }
        }
    }
    return true;
}

bool computeCornerError(
    const Eigen::Matrix3d& H_est,
    const Eigen::Matrix3d& H_gt,
    int img_width,
    int img_height,
    double& out_error
) {
    if (!isValidHomography(H_est, img_width, img_height)) {
        return false;
    }

    const double W = static_cast<double>(img_width - 1);
    const double H = static_cast<double>(img_height - 1);
    const Point2D corners[4] = {
        {0.0, 0.0},
        {W,   0.0},
        {W,   H},
        {0.0, H}
    };

    double sum_err = 0.0;
    for (int i = 0; i < 4; ++i) {
        Eigen::Vector3d a(corners[i].x, corners[i].y, 1.0);
        Eigen::Vector3d p_est = H_est * a;
        Eigen::Vector3d p_gt = H_gt * a;

        if (std::abs(p_est(2)) < 1e-9 || !std::isfinite(p_est(2))) return false;
        if (std::abs(p_gt(2)) < 1e-9 || !std::isfinite(p_gt(2))) return false;

        double ex = p_est(0) / p_est(2);
        double ey = p_est(1) / p_est(2);
        double gx = p_gt(0) / p_gt(2);
        double gy = p_gt(1) / p_gt(2);

        if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(gx) || !std::isfinite(gy)) {
            return false;
        }

        sum_err += std::hypot(ex - gx, ey - gy);
    }

    out_error = sum_err / 4.0;
    return std::isfinite(out_error);
}