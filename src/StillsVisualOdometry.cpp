#include "StillsVisualOdometry.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace stillsvo {
cv::Mat reduceFrame(const cv::Mat& frame)
{
    cv::Mat grey;
    if (frame.channels() == 3) cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);
    else grey = frame;
    // Same size as IMREAD_REDUCED_*_4 (ceil(dim / 4)).
    cv::Mat out;
    cv::resize(grey, out, cv::Size((grey.cols + 3) / 4, (grey.rows + 3) / 4), 0, 0, cv::INTER_AREA);
    return out;
}

cv::Mat readReducedJpeg(const std::string& path)
{
    cv::Mat img = cv::imread(path, cv::IMREAD_REDUCED_GRAYSCALE_4);
    if (img.empty()) throw std::runtime_error("stillsvo: cannot read " + path);
    return img;
}
}  // namespace stillsvo

VoFeatureExtractor::VoFeatureExtractor() : sift_(cv::SIFT::create(stillsvo::kFeatures)) {}

VoFeatures VoFeatureExtractor::extract(const cv::Mat& reduced_grey, int full_width) const
{
    VoFeatures f;
    cv::Mat des;
    sift_->detectAndCompute(reduced_grey, cv::noArray(), f.kp, des);
    f.des = des.clone();
    f.size = reduced_grey.size();
    f.full_width = full_width;
    return f;
}

VoPair registerVoPair(const VoFeatures& a, const VoFeatures& b)
{
    VoPair out;   // registered = false: Python's register() returning None
    if (a.des.empty() || b.des.empty() || a.kp.size() < 10 || b.kp.size() < 10) return out;
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(a.des, b.des, knn, 2);
    std::vector<cv::Point2f> p1, p2;
    for (const auto& m : knn) {
        if (m.size() == 2 && m[0].distance < stillsvo::kRatio * m[1].distance) {
            p1.push_back(a.kp[m[0].queryIdx].pt);
            p2.push_back(b.kp[m[0].trainIdx].pt);
        }
    }
    if (p1.size() < 10) return out;
    cv::Mat inl;
    const cv::Mat M = cv::estimateAffinePartial2D(p1, p2, inl, cv::RANSAC, stillsvo::kRansacPx, 5000, 0.999);
    if (M.empty()) return out;
    const double a00 = M.at<double>(0, 0), a01 = M.at<double>(0, 1), tx = M.at<double>(0, 2);
    const double a10 = M.at<double>(1, 0), a11 = M.at<double>(1, 1), ty = M.at<double>(1, 2);
    const double det = a00 * a11 - a01 * a10;
    if (std::abs(det) < 1e-6) return out;   // degenerate model -> failed pair
    // Point of still i that lands on the centre of still i+1: solve A p = c - t.
    const double cx = a.size.width / 2.0, cy = a.size.height / 2.0;
    const double rx = cx - tx, ry = cy - ty;
    const double px = (a11 * rx - a01 * ry) / det, py = (-a10 * rx + a00 * ry) / det;
    const double s = static_cast<double>(a.full_width) / a.size.width;
    out.registered = true;
    out.matches = static_cast<int>(p1.size());
    out.inliers = cv::countNonZero(inl);
    out.disp_x = (px - cx) * s;
    out.disp_y = (py - cy) * s;
    out.rot_deg = std::atan2(a10, a00) * 180.0 / M_PI;
    out.scale = std::hypot(a00, a10);
    out.ok = out.inliers >= stillsvo::kMinInliers;
    return out;
}

VoCalibration VoCalibration::load(const std::string& calib_json, const std::string& noise_json)
{
    VoCalibration c;
    cv::FileStorage fc(calib_json, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fc.isOpened()) throw std::runtime_error("VoCalibration: cannot open " + calib_json);
    const cv::FileNode W = fc["W"];
    if (W.type() != cv::FileNode::SEQ || W.size() != 4) throw std::runtime_error("VoCalibration: W must be 4x2");
    for (int r = 0; r < 4; ++r) {
        const cv::FileNode row = W[r];
        if (row.size() != 2) throw std::runtime_error("VoCalibration: W must be 4x2");
        c.W[r][0] = static_cast<double>(row[0]);
        c.W[r][1] = static_cast<double>(row[1]);
    }
    cv::FileStorage fn(noise_json, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fn.isOpened()) throw std::runtime_error("VoCalibration: cannot open " + noise_json);
    const cv::FileNode ok = fn["vo_ok"], fail = fn["vo_fail"];
    if (ok.empty() || fail.empty()) throw std::runtime_error("VoCalibration: noise model lacks vo_ok/vo_fail");
    c.k_ok = static_cast<double>(ok["k"]);   c.s0_ok = static_cast<double>(ok["s0"]);
    c.k_fail = static_cast<double>(fail["k"]); c.s0_fail = static_cast<double>(fail["s0"]);
    c.sigma_a = static_cast<double>(fn["sigma_a"]);
    if (!(c.s0_ok > 0) || !(c.s0_fail > 0) || !(c.sigma_a > 0))
        throw std::runtime_error("VoCalibration: bad noise model values");
    return c;
}

void loadCompassDeviation(const std::string& json, VoReplayParams& params)
{
    cv::FileStorage f(json, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!f.isOpened()) throw std::runtime_error("loadCompassDeviation: cannot open " + json);
    if (f["sA"].empty() || f["sBC"].empty() || f["q"].empty())
        throw std::runtime_error("loadCompassDeviation: " + json + " lacks sA/sBC/q");
    params.dev_sd_a = static_cast<double>(f["sA"]);
    params.dev_sd_bc = static_cast<double>(f["sBC"]);
    params.dev_q = static_cast<double>(f["q"]);
    if (!(params.dev_sd_a > 0) || !(params.dev_sd_bc > 0) || !(params.dev_q >= 0) || params.dev_sd_bc > M_PI / 2)
        throw std::runtime_error("loadCompassDeviation: bad values in " + json);
}

bool headingIsConstant(const std::vector<StillRecord>& track)
{
    for (const StillRecord& r : track)
        if (std::abs(r.s.heading_rad - track.front().s.heading_rad) > 1e-6) return false;
    return true;
}

VoStep VoStepModel::step(const StillSensors& from, const StillSensors& to, const VoPair& pair, double width_px)
{
    if (!have_t0_) { t0_ = from.time_s; have_t0_ = true; }
    const bool blind = !pair.ok && last_ok_len_.empty();   // before the first ok pair: a zero step
    double F, R;
    if (pair.ok) {
        // design(): [alt_i dx/W, alt_i dy/W, d(alt tan Omega), d(alt tan Kappa)] @ W
        const double x[4] = {from.agl_m * pair.disp_x / width_px, from.agl_m * pair.disp_y / width_px,
                             to.agl_m * std::tan(to.omega_rad) - from.agl_m * std::tan(from.omega_rad),
                             to.agl_m * std::tan(to.kappa_rad) - from.agl_m * std::tan(from.kappa_rad)};
        F = R = 0.0;
        for (int k = 0; k < 4; ++k) { F += x[k] * cal_.W[k][0]; R += x[k] * cal_.W[k][1]; }
        last_ok_len_.push_back(std::hypot(F, R));
        if (static_cast<int>(last_ok_len_.size()) > stillsvo::kPriorWindow) last_ok_len_.pop_front();
    } else {
        // predict_steps(prior="steplen"): forward along the heading by the median of the last 5 ok step lengths;
        // before the first ok pair a zero step (declared causal deviation, see the header).
        double prior = 0.0;
        if (!last_ok_len_.empty()) {
            std::vector<double> v(last_ok_len_.begin(), last_ok_len_.end());
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            prior = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
        }
        F = prior; R = 0.0;
    }
    const double h = from.heading_rad;   // body_to_world with the heading of still i
    VoStep s;
    s.dE = F * std::sin(h) + R * std::cos(h);
    s.dN = F * std::cos(h) - R * std::sin(h);
    s.heading = h;
    const double u = std::hypot(s.dE, s.dN);
    s.var = pair.ok ? (cal_.k_ok * u) * (cal_.k_ok * u) + cal_.s0_ok * cal_.s0_ok
                    : (cal_.k_fail * u) * (cal_.k_fail * u) + cal_.s0_fail * cal_.s0_fail;
    if (blind && cal_.blind_vmax > 0) {   // see the header: blind-start bound
        const double t1 = from.time_s - t0_, t2 = to.time_s - t0_;
        s.var = std::max(s.var, cal_.blind_vmax * cal_.blind_vmax / 4.0 * (t2 * t2 - t1 * t1));
    }
    return s;
}

VoPairCsvWriter::VoPairCsvWriter(const std::string& path, int full_w, int full_h)
{
    f_ = std::fopen(path.c_str(), "w");
    if (!f_) throw std::runtime_error("VoPairCsvWriter: cannot write " + path);
    std::fprintf(f_, "From_Num,To_Num,Matches,Inliers,Disp_X_Px,Disp_Y_Px,Rot_Deg,Scale,Ok\n");
    std::fprintf(f_, "#full_res,%d,%d,,,,,,\n", full_w, full_h);
}

void VoPairCsvWriter::write(int from_num, int to_num, const VoPair& p)
{
    if (!p.registered) std::fprintf(f_, "%d,%d,0,0,,,,,0\n", from_num, to_num);
    else std::fprintf(f_, "%d,%d,%d,%d,%.3f,%.3f,%.4f,%.5f,%d\n", from_num, to_num, p.matches, p.inliers, p.disp_x,
                      p.disp_y, p.rot_deg, p.scale, p.ok ? 1 : 0);
    std::fflush(f_);
}

VoPairCsvWriter::~VoPairCsvWriter()
{
    if (f_) std::fclose(f_);
}

namespace {
cv::Size fullSizeOf(const LiveVoSource& s)
{
    if (s.track.empty()) throw std::runtime_error("LiveStillsVo: empty sensor track");
    const cv::Mat first = cv::imread(s.image_dir + "/" + s.track.front().filename, cv::IMREAD_GRAYSCALE);
    if (first.empty()) throw std::runtime_error("LiveStillsVo: cannot read " + s.track.front().filename);
    return first.size();   // as the Python reference: one full decode of the first still
}
}  // namespace

LiveStillsVo::LiveStillsVo(const LiveVoSource& src) : LiveStillsVo(src, fullSizeOf(src)) {}

LiveStillsVo::LiveStillsVo(const LiveVoSource& src, cv::Size full)
    : src_(src), model_(src.cal), log_(src.pair_log_csv, full.width, full.height), full_w_(full.width)
{
    for (size_t k = 0; k < src_.track.size(); ++k) row_of_frame_[src_.track[k].video_idx] = k;
}

bool LiveStillsVo::step(int frame_idx, VoStep& out)
{
    const auto it = row_of_frame_.find(frame_idx);
    if (it == row_of_frame_.end())
        throw std::runtime_error("LiveStillsVo: frame " + std::to_string(frame_idx) + " is not in the sensor track");
    const size_t k = it->second;
    VoFeatures cur = ex_.extract(stillsvo::readReducedJpeg(src_.image_dir + "/" + src_.track[k].filename), full_w_);
    if (prev_row_ < 0) {
        prev_ = std::move(cur);
        prev_row_ = static_cast<long>(k);
        return false;
    }
    if (static_cast<long>(k) != prev_row_ + 1)
        throw std::runtime_error("LiveStillsVo: stills not consecutive (row " + std::to_string(prev_row_) + " -> " +
                                 std::to_string(k) + ")");
    last_pair_ = registerVoPair(prev_, cur);
    log_.write(src_.track[prev_row_].num, src_.track[k].num, last_pair_);
    out = model_.step(src_.track[prev_row_].s, src_.track[k].s, last_pair_, full_w_);
    prev_ = std::move(cur);
    prev_row_ = static_cast<long>(k);
    return true;
}
