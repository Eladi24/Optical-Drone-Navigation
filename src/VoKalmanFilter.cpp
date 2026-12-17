#include "VoKalmanFilter.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

// ---------------------------------------------------------------- replay file
VoReplay VoReplay::load(const std::string& path)
{
    std::ifstream f(path);
    if (!f) throw std::runtime_error("VoReplay: cannot open " + path);
    VoReplay r;
    std::string line;
    if (!std::getline(f, line) || line.rfind("#", 0) != 0) throw std::runtime_error("VoReplay: missing header in " + path);
    std::stringstream hs(line.substr(1));
    std::string kv;
    int seen = 0;
    while (std::getline(hs, kv, ',')) {
        const auto eq = kv.find('=');
        if (eq == std::string::npos) continue;
        std::string k = kv.substr(0, eq);
        k.erase(0, k.find_first_not_of(' '));
        const double v = std::stod(kv.substr(eq + 1));
        if (k == "sigma_a") { r.params.sigma_a = v; ++seen; }
        else if (k == "chi2") { r.params.chi2 = v; ++seen; }
        else if (k == "r_agree") { r.params.r_agree = v; ++seen; }
        else if (k == "min_inliers") { r.params.min_inliers = static_cast<int>(v); ++seen; }
        else if (k == "min_support") { r.params.min_support = static_cast<int>(v); ++seen; }
        else if (k == "recover_after") { r.params.recover_after = static_cast<int>(v); ++seen; }
        else if (k == "half_stills") { r.params.half_stills = static_cast<int>(v); ++seen; }
        else if (k == "half_m") { r.params.half_m = v; ++seen; }
    }
    if (seen != 8) throw std::runtime_error("VoReplay: header incomplete in " + path);
    if (!std::getline(f, line) || line.rfind("Frame,", 0) != 0) throw std::runtime_error("VoReplay: missing column row");
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ls(line);
        std::string a, b, c, d;
        if (!std::getline(ls, a, ',') || !std::getline(ls, b, ',') || !std::getline(ls, c, ',') || !std::getline(ls, d, ','))
            throw std::runtime_error("VoReplay: bad row '" + line + "'");
        r.steps[std::stoi(a)] = VoStep{std::stod(b), std::stod(c), std::stod(d)};
    }
    return r;
}

// ---------------------------------------------------------------- filter
VoKalmanFilter::VoKalmanFilter(const VoReplayParams& params) : prm_(params) {}

void VoKalmanFilter::resetPosition(double e, double n)
{
    const double sa2 = prm_.sigma_a * prm_.sigma_a;
    x_[0] = e; x_[1] = n;
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < kN; ++c) P_[r][c] = P_[c][r] = 0.0;
    P_[0][0] = P_[1][1] = sa2;
}

void VoKalmanFilter::initialize(double e, double n)
{
    for (int r = 0; r < kN; ++r) {
        x_[r] = 0.0;
        for (int c = 0; c < kN; ++c) P_[r][c] = 0.0;
    }
    P_[2][2] = prm_.dev_sd_a * prm_.dev_sd_a;
    P_[3][3] = P_[4][4] = prm_.dev_sd_bc * prm_.dev_sd_bc;
    resetPosition(e, n);
    // clear-evidence flag (see VoKalmanFilter.hpp): Pc starts equal to P
    Pc_ = P_[0][0];
    initialized_ = true;
}

namespace {
// stills_odometry_fusion.py _local_linear_offset(), one coordinate pair at a time.
void localLinearOffset(const std::vector<double>& oe, const std::vector<double>& on, const std::vector<double>& ds,
                       double h, double& out_e, double& out_n)
{
    const size_t m = ds.size();
    std::vector<double> w(m);
    for (size_t k = 0; k < m; ++k) {
        const double t = std::max(1.0 - std::pow(std::abs(ds[k]) / h, 3), 0.0);
        const double wk = t * t * t;
        w[k] = wk > 1e-9 ? wk : 1e-9;
    }
    size_t nearest = 0;
    for (size_t k = 1; k < m; ++k)
        if (std::abs(ds[k]) < std::abs(ds[nearest])) nearest = k;
    if (m >= 3) {
        const double mn = *std::min_element(ds.begin(), ds.end());
        const double mx = *std::max_element(ds.begin(), ds.end());
        const double span = mx - mn;
        const double gap = (mn < 0.0 && 0.0 < mx) ? 0.0 : std::abs(ds[nearest]);
        if (gap <= span) {
            double a = 0, b = 0, c = 0, be0 = 0, be1 = 0, bn0 = 0, bn1 = 0;
            for (size_t k = 0; k < m; ++k) {
                a += w[k]; b += w[k] * ds[k]; c += w[k] * ds[k] * ds[k];
                be0 += w[k] * oe[k]; be1 += w[k] * ds[k] * oe[k];
                bn0 += w[k] * on[k]; bn1 += w[k] * ds[k] * on[k];
            }
            const double det = a * c - b * b;
            if (std::abs(det) >= 1e-9) {
                out_e = (c * be0 - b * be1) / det;   // intercept = offset at ds = 0
                out_n = (c * bn0 - b * bn1) / det;
                return;
            }
        }
    }
    out_e = oe[nearest];
    out_n = on[nearest];
}
}  // namespace

bool VoKalmanFilter::consensusAtLatest(double& c_e, double& c_n) const
{
    if (pe_.empty()) return false;
    const int i = static_cast<int>(pe_.size()) - 1;
    std::vector<int> win;   // indices into anchors_
    for (int k = 0; k < static_cast<int>(anchors_.size()); ++k) {
        const int s = anchors_[k].still;
        const bool in = prm_.half_m >= 0.0 ? std::abs(path_s_[s] - path_s_[i]) <= prm_.half_m
                                           : std::abs(s - i) <= prm_.half_stills;
        if (in) win.push_back(k);
    }
    if (static_cast<int>(win.size()) < prm_.min_support) return false;
    const size_t m = win.size();
    std::vector<double> oe(m), on(m);
    for (size_t j = 0; j < m; ++j) {
        const Anchor& a = anchors_[win[j]];
        oe[j] = a.e - pe_[a.still];
        on[j] = a.n - pn_[a.still];
    }
    auto near = [&](size_t j, size_t k) { return std::hypot(oe[j] - oe[k], on[j] - on[k]) <= prm_.r_agree; };
    size_t best = 0;
    int best_votes = -1;
    for (size_t j = 0; j < m; ++j) {
        int v = 0;
        for (size_t k = 0; k < m; ++k) v += near(j, k);
        if (v > best_votes) { best_votes = v; best = j; }   // first max, as np.argmax
    }
    if (best_votes < prm_.min_support) return false;
    std::vector<double> me, mn, ds;
    double h = 0.0;
    for (size_t k = 0; k < m; ++k) h = std::max(h, std::abs(path_s_[anchors_[win[k]].still] - path_s_[i]));
    h = prm_.half_m >= 0.0 ? prm_.half_m : h + 1.0;
    for (size_t k = 0; k < m; ++k) {
        if (!near(best, k)) continue;
        me.push_back(oe[k]); mn.push_back(on[k]);
        ds.push_back(path_s_[anchors_[win[k]].still] - path_s_[i]);
    }
    double off_e = 0, off_n = 0;
    localLinearOffset(me, mn, ds, h, off_e, off_n);
    c_e = pe_[i] + off_e;
    c_n = pn_[i] + off_n;
    return true;
}

VoKalmanFilter::Result VoKalmanFilter::advance(const VoStep* step, bool has_anchor, double z_e, double z_n, int inliers,
                                               int runner_up_inliers)
{
    if (!initialized_) throw std::runtime_error("VoKalmanFilter::advance before initialize");
    const double sa2 = prm_.sigma_a * prm_.sigma_a;
    // odometry bookkeeping + predict
    if (pe_.empty()) {
        pe_.push_back(0.0); pn_.push_back(0.0); path_s_.push_back(0.0);
    } else {
        if (!step) throw std::runtime_error("VoKalmanFilter: missing VO step for still " + std::to_string(pe_.size()));
        pe_.push_back(pe_.back() + step->dE);
        pn_.push_back(pn_.back() + step->dN);
        path_s_.push_back(path_s_.back() + std::hypot(step->dE, step->dN));
        double uE = step->dE, uN = step->dN;
        if (prm_.deviationOn()) {
            if (!std::isfinite(step->heading))
                throw std::runtime_error("VoKalmanFilter: compass deviation is on but the VO step has no heading");
            const double b[3] = {1.0, std::sin(step->heading), std::cos(step->heading)};
            const double beta = b[0] * x_[2] + b[1] * x_[3] + b[2] * x_[4];
            uE = std::cos(beta) * step->dE - std::sin(beta) * step->dN;
            uN = std::sin(beta) * step->dE + std::cos(beta) * step->dN;
            // P = F P F' with F = I + [d(Ru)/dbeta b'] in the position rows, d(Ru)/dbeta = (-uN, uE)
            const double J[2] = {-uN, uE};
            double FP[kN][kN];
            for (int r = 0; r < kN; ++r)
                for (int c = 0; c < kN; ++c) {
                    FP[r][c] = P_[r][c];
                    if (r < 2) for (int k = 0; k < 3; ++k) FP[r][c] += J[r] * b[k] * P_[2 + k][c];
                }
            for (int r = 0; r < kN; ++r)
                for (int c = 0; c < kN; ++c) {
                    P_[r][c] = FP[r][c];
                    if (c < 2) for (int k = 0; k < 3; ++k) P_[r][c] += FP[r][2 + k] * J[c] * b[k];
                }
            const double q = prm_.dev_q * std::hypot(step->dE, step->dN);
            for (int k = 2; k < kN; ++k) P_[k][k] += q;
        }
        x_[0] += uE; x_[1] += uN;
        P_[0][0] += step->var; P_[1][1] += step->var;
        // clear-evidence flag: Pc grows by the same step variance as P
        Pc_ += step->var;
    }
    Result r;
    r.pred_e = x_[0]; r.pred_n = x_[1];
    const int still = static_cast<int>(pe_.size()) - 1;
    if (has_anchor && inliers >= prm_.min_inliers) {
        anchors_.push_back({still, z_e, z_n});
        r.had_anchor = true;
        const double re = z_e - x_[0], rn = z_n - x_[1];
        r.innovation_m = std::hypot(re, rn);
        const double s00 = P_[0][0] + sa2, s01 = P_[0][1], s10 = P_[1][0], s11 = P_[1][1] + sa2;
        const double det = s00 * s11 - s01 * s10;
        const double i00 = s11 / det, i01 = -s01 / det, i10 = -s10 / det, i11 = s00 / det;
        const double d2 = re * (i00 * re + i01 * rn) + rn * (i10 * re + i11 * rn);
        if (d2 > prm_.chi2) {
            r.rejected = true;
            if (++consec_ >= prm_.recover_after) {
                double ce, cn;
                if (consensusAtLatest(ce, cn)) {
                    if (std::hypot(ce - x_[0], cn - x_[1]) > prm_.r_agree) {
                        resetPosition(ce, cn);
                        r.reset = true;
                        // clear-evidence flag: a reset never restores confidence
                        Pc_ = std::max(Pc_, sa2);
                    }
                    consec_ = 0;
                }
            }
        } else {
            // clear-evidence flag: Pc shrinks only on a CLEAR accepted anchor (double division: int / int truncates),
            // with the gain the filter really applies, taken from P_ before the update loop below changes it
            // K = P H' S^-1 ; x += K r ; P -= K (H P)   (H picks the position)
            if (static_cast<double>(runner_up_inliers) / inliers < kClearCut) {
                const double k = P_[0][0] / (P_[0][0] + sa2);
                Pc_ = (1 - k) * (1 - k) * Pc_ + k * k * sa2;
            }
            double HP[2][kN];
            for (int c = 0; c < kN; ++c) { HP[0][c] = P_[0][c]; HP[1][c] = P_[1][c]; }
            for (int row = 0; row < kN; ++row) {
                const double pe = P_[row][0], pn = P_[row][1];
                const double k0 = pe * i00 + pn * i10, k1 = pe * i01 + pn * i11;
                x_[row] += k0 * re + k1 * rn;
                for (int c = 0; c < kN; ++c) P_[row][c] -= k0 * HP[0][c] + k1 * HP[1][c];
            }
            consec_ = 0;
        }
    }
    r.e = x_[0]; r.n = x_[1];
    if (!prm_.deviationOn()) {   // the flag is defined only for the 2-state filter (P = sigma^2 I), see the header
        r.flag_on   = true;
        r.sqrt_p    = std::sqrt(P_[0][0]);
        r.sqrt_pc   = std::sqrt(Pc_);
        r.uncertain = !(r.sqrt_pc <= prm_.sigma_a);   // written so that a NaN Pc reads UNCERTAIN, never TRACKING
        r.r95       = std::sqrt(kChi2_95 * (Pc_ + sa2));
    }
    return r;
}
