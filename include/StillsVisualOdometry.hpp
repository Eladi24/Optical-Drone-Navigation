#pragma once
// Stills visual odometry in C++ (2026-11-29, plan "Port the stills VO to C++"): the VO step that KF-VO
// (VoKalmanFilter) predicts with, computed causally from consecutive stills instead of replayed from
// CSV Files/vo_replay_<sample>.csv.
//
// Two parts, each an exact mirror of the Python reference (constants unchanged):
//  * registerVoPair()  = scripts/stills_visual_odometry.py register(): SIFT (3000) on a 1/4-res grey still, BF L2 knn,
//    Lowe 0.8, >= 10 good, estimateAffinePartial2D RANSAC 3 px / 5000 / 0.999; the nadir displacement is where the
//    centre of still i+1 lies in still i's pixels, minus the centre (full-res px, image frame of still i); ok iff
//    RANSAC inliers >= 30.
//  * VoStepModel       = scripts/stills_odometry_fusion.py design() x calibration W -> body (forward, right) step,
//    predict_steps(prior="steplen") for failed pairs, body_to_world() by the compass heading of still i, and
//    causal_fusion_compare.step_var() for the variance (frozen noise model).
// Declared causal deviation: before the FIRST ok pair Python's prior is the whole-flight median ok step (future data);
// here it is a ZERO step with the vo_fail variance (platform-agnostic: steps are ~80 m/still on UAV-VisLoc, ~3.4 m on
// AerialVL). The Python reference has the same option (predict_steps(..., causal_fallback=True)).
// Blind-start bound (2026-12-14, INVESTIGATION_LOG "VO drift vs KF-VO covariance"): those zero steps used to add only
// s0_fail^2 of variance per step, so P claimed ~45 m while flight 08 flew 9.3 km over open water. Until the first ok
// pair, a zero step's variance is now max(vo_fail variance, v_max^2/4 (T_to^2 - T_from^2)), T = seconds since the
// first still: the steps telescope to (v_max T)^2 / 4, the per-axis variance of a uniform disc of radius v_max T
// (unknown but speed-bounded, possibly straight-line, motion). Mirrors causal_fusion_compare.step_var (BLIND_VMAX).
// No GNSS input: altitude (AGL), attitude (Omega, Kappa) and compass (Phi1) are the platform's own sensors.
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <cstdio>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "TelemetryImporter.hpp"   // StillSensors, loadStillSensorTrack
#include "VoKalmanFilter.hpp"      // VoStep

struct VoFeatures {
    std::vector<cv::KeyPoint> kp;
    cv::Mat des;          // owned copy (never aliases a caller's frame buffer: stale-cache rule)
    cv::Size size;        // the 1/4-res image the features came from
    int full_width = 0;   // full-res width, to convert 1/4-res px back to full-res px exactly
};

struct VoPair {
    bool registered = false;   // false = register() returned None (Python writes an empty row)
    int matches = 0, inliers = 0;
    double disp_x = 0, disp_y = 0;   // full-res px, image frame of the FROM still
    double rot_deg = 0, scale = 0;
    bool ok = false;                 // registered && inliers >= kMinInliers
};

namespace stillsvo {
constexpr int    kFeatures   = 3000;
constexpr double kRatio      = 0.8;
constexpr double kRansacPx   = 3.0;   // at 1/4 resolution
constexpr int    kMinInliers = 30;
constexpr int    kPriorWindow = 5;    // predict_steps: median of the last 5 ok step lengths
constexpr double kBlindMaxSpeed = 30.0;   // m/s, platform speed bound for the blind-start variance (fixed, not tuned)

// Full-res BGR or grey frame -> the 1/4-res grey image the VO runs on (INTER_AREA; the live-loop input).
cv::Mat reduceFrame(const cv::Mat& frame);
// Original JPEG decoded like the Python reference (IMREAD_REDUCED_GRAYSCALE_4).
cv::Mat readReducedJpeg(const std::string& path);
}  // namespace stillsvo

class VoFeatureExtractor {
public:
    VoFeatureExtractor();
    VoFeatures extract(const cv::Mat& reduced_grey, int full_width) const;
private:
    cv::Ptr<cv::SIFT> sift_;
};

VoPair registerVoPair(const VoFeatures& from, const VoFeatures& to);

struct VoCalibration {
    double W[4][2] = {};                 // CSV Files/stills_vo_calibration.json "W"
    double k_ok = 0, s0_ok = 0;          // noise_model.json vo_ok
    double k_fail = 0, s0_fail = 0;      // noise_model.json vo_fail
    double sigma_a = 0;                  // noise_model.json sigma_a (KF-VO anchor noise, m per axis)
    double blind_vmax = stillsvo::kBlindMaxSpeed;   // blind-start bound speed, m/s; 0 = off (DRONENAV_NO_BLIND_BOUND)
    // Reads both JSON files (cv::FileStorage). Throws std::runtime_error if either is missing or malformed.
    static VoCalibration load(const std::string& calib_json, const std::string& noise_json);
};

// KF-VO compass-deviation priors (VoReplayParams::dev_*) from Images/causal_fusion/heading_deviation_live.json (written
// by scripts/kfvo_deviation_v3.py --export-live; rad, rad, rad^2/m). Throws if missing or malformed.
void loadCompassDeviation(const std::string& json, VoReplayParams& params);
// True when every still carries the same compass heading, i.e. a placeholder (AerialVL: 90 deg), not a compass.
bool headingIsConstant(const std::vector<StillRecord>& track);

class VoStepModel {
public:
    explicit VoStepModel(const VoCalibration& cal) : cal_(cal) {}
    // World step (E, N metres) from still `from` to still `to`, and its per-axis variance. `width_px` = full-res
    // image width (the design matrix uses disp / width).
    VoStep step(const StillSensors& from, const StillSensors& to, const VoPair& pair, double width_px);
private:
    VoCalibration cal_;
    std::deque<double> last_ok_len_;
    bool have_t0_ = false;
    double t0_ = 0;   // capture time of the first still seen (the blind-start clock's origin)
};

// Writes the Python stills_vo CSV schema (From_Num,To_Num,Matches,Inliers,Disp_X_Px,Disp_Y_Px,Rot_Deg,Scale,Ok plus the
// "#full_res" row) so scripts/stills_odometry_fusion.load_flight reads a C++ run unchanged.
class VoPairCsvWriter {
public:
    VoPairCsvWriter(const std::string& path, int full_w, int full_h);
    void write(int from_num, int to_num, const VoPair& p);
private:
    std::FILE* f_ = nullptr;
public:
    ~VoPairCsvWriter();
    VoPairCsvWriter(const VoPairCsvWriter&) = delete;
    VoPairCsvWriter& operator=(const VoPairCsvWriter&) = delete;
};

// Everything the frame loop needs to run the stills VO live for one flight (built by Main for dataset samples).
struct LiveVoSource {
    std::vector<StillRecord> track;   // flight CSV rows, file order
    std::string image_dir;            // original stills (the live input: pre-registered Stage B rule, 2026-11-29)
    VoCalibration cal;
    VoReplayParams params;            // KF-VO constants (sigma_a from the noise model) + consensus window
    std::string pair_log_csv;         // per-pair audit CSV, Python stills_vo schema
};

// Live stills VO: call step() once per processed still, in order. Returns false for the first still (no step yet);
// otherwise fills `out` with the world step from the previous still. The previous still's features are held by value.
// Throws if a frame is not in the track or the stills are not consecutive rows (a skipped still would silently
// become one long "step" between non-neighbours).
class LiveStillsVo {
public:
    explicit LiveStillsVo(const LiveVoSource& src);
    bool step(int frame_idx, VoStep& out);
    const VoPair& lastPair() const { return last_pair_; }
private:
    LiveStillsVo(const LiveVoSource& src, cv::Size full);
    const LiveVoSource& src_;
    std::unordered_map<int, size_t> row_of_frame_;
    VoFeatureExtractor ex_;
    VoStepModel model_;
    VoPairCsvWriter log_;
    VoFeatures prev_;
    long prev_row_ = -1;
    int full_w_ = 0;
    VoPair last_pair_;
};
