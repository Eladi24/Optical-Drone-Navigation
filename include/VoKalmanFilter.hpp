#pragma once
// VO-driven 2-state Kalman filter for the live loop ("KF-VO", INVESTIGATION_LOG "Causal Fusion Comparison",
// 2026-11-26). C++ port of scripts/causal_fusion_compare.py run_kf_vo(): it replaced the constant-velocity
// DroneKalmanFilter as the dataset pipeline's live filter after winning the pre-registered causal comparison
// (design set combined mean/median 962/188 m -> 198/75 m).
//
// State = position (E, N) in metres in a local frame. Per still:
//   predict: x += VO world step u_i, P += var_i * I          (var_i from the frozen Phase A noise model)
//   update:  anchor z (raw match, only if inliers >= min_inliers), R = sigma_a^2 I, rejected when the squared
//            Mahalanobis distance of the innovation exceeds chi2 (9.21 = chi2_2, 99%)
//   recovery: after recover_after consecutive rejected anchors, the causal consensus at this still (the
//            local_consensus vote of stills_odometry_fusion.py over past anchors, loclin offset) is computed;
//            if it lies > r_agree from the filter, the filter is reset there (P = sigma_a^2 I).
// The VO steps are replayed from CSV Files/vo_replay_<sample>.csv (written by causal_fusion_compare.py
// --export-replay from the precomputed stills VO, past values only): an interim until VO runs in C++.
//
// Compass deviation ("v3", 2026-12-15, INVESTIGATION_LOG "Pre-registration: KF-VO v3"; port of
// scripts/kfvo_deviation_v3.py run_v3): the VO step is rotated into the world by the compass heading h, and the compass
// error depends on h. Three extra states model it, beta(h) = A + B sin h + C cos h, and are learned from the anchors:
//   predict: x += R(beta) u (beta counter-clockwise in E/N), P through the Jacobian, + dev_q |u| on A, B, C
//   reset:   re-centres the position only; A, B, C and their covariance are kept, cross terms zeroed
// dev_sd_a = dev_sd_bc = dev_q = 0 (the default) is exactly the previous 2-state filter. The consensus keeps using the
// uncorrected odometry. Only valid with a real compass: never enable it on a constant placeholder heading.
//
// Clear-evidence UNCERTAIN flag ("(c) step 2", 2026-12-17, INVESTIGATION_LOG "RESULT: (c) step 2"; port of
// scripts/clear_evidence_flag_design.py run_with_pc + flag). Report only: it never changes x_ or P_. Beside the filter's
// position variance P (per axis) it keeps Pc, the variance if only CLEAR anchors counted as evidence:
//   clear anchor:  runner_up_inliers / inliers < kClearCut (runner-up = best verified candidate > 150 m from the winner)
//   start Pc = P; every VO step Pc += var (same as P); accepted CLEAR anchor Pc = (1-k)^2 Pc + k^2 sigma_a^2 with k the
//   position gain the filter really applied (from P before its update); ambiguous or rejected anchor: Pc unchanged;
//   reset: Pc = max(Pc, sigma_a^2).  UNCERTAIN iff sqrt(Pc) > sigma_a, else TRACKING with r95 = sqrt(5.991 (Pc + sigma_a^2)).
// Defined only with the compass deviation OFF (P is then sigma^2 I); with it on, Result::flag_on is false and the flag
// fields are NaN (user decision 2026-12-17: the tested configuration only).
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

struct VoReplayParams {
    double sigma_a       = 23.0;   // per-axis anchor noise (m)
    double chi2          = 9.21;
    double r_agree       = 150.0;
    int    min_inliers   = 16;
    int    min_support   = 3;
    int    recover_after = 3;
    int    half_stills   = 10;     // consensus window in stills (used when half_m < 0)
    double half_m        = -1.0;   // consensus window in metres of odometry path (>= 0 overrides half_stills)
    double dev_sd_a      = 0.0;    // prior sd of the deviation's constant A (rad); all three dev_* 0 = off
    double dev_sd_bc     = 0.0;    // prior sd of B and C (rad)
    double dev_q         = 0.0;    // random-walk variance of each of A, B, C per metre of VO step (rad^2/m)
    bool deviationOn() const { return dev_sd_a > 0.0 || dev_sd_bc > 0.0 || dev_q > 0.0; }
};

struct VoStep {
    double dE = 0, dN = 0, var = 0;
    double heading = std::numeric_limits<double>::quiet_NaN();   // compass heading (rad) the step was rotated with
};

// Replay file: "# key=value, ..." header line, then Frame,dE,dN,Var rows (Frame = video frame of the still the
// step ENDS at). Throws std::runtime_error on a malformed file.
struct VoReplay {
    VoReplayParams params;
    std::unordered_map<int, VoStep> steps;   // keyed by Frame
    static VoReplay load(const std::string& path);
};

class VoKalmanFilter {
public:
    explicit VoKalmanFilter(const VoReplayParams& params);

    void initialize(double e, double n);
    bool initialized() const { return initialized_; }

    struct Result {
        double e = 0, n = 0;            // filtered
        double pred_e = 0, pred_n = 0;  // after the odometry step, before the anchor
        double innovation_m = 0;        // |z - prediction| (0 without anchor)
        bool   had_anchor = false, rejected = false, reset = false;
        // clear-evidence flag (see the header); NaN / false when flag_on is false
        bool   flag_on = false, uncertain = false;
        double sqrt_p  = std::numeric_limits<double>::quiet_NaN();
        double sqrt_pc = std::numeric_limits<double>::quiet_NaN();
        double r95     = std::numeric_limits<double>::quiet_NaN();
    };
    // Advance one still. `step` is required for every still after the first (throws otherwise). runner_up_inliers =
    // PositionEstimate::runner_up_inliers of this still's match (0 = no runner-up); used only by the flag.
    Result advance(const VoStep* step, bool has_anchor, double z_e, double z_n, int inliers, int runner_up_inliers);

    static constexpr double kClearCut = 0.5;     // declared 2026-11-29, never tuned
    static constexpr double kChi2_95  = 5.991;   // 2-D chi-square 95% (r95)

    // Causal consensus at the latest still over the anchors seen so far (exposed for tests). False = none.
    bool consensusAtLatest(double& c_e, double& c_n) const;

    // Learned compass deviation {A, B, C} in rad (zeros when off).
    std::vector<double> deviation() const { return {x_[2], x_[3], x_[4]}; }

private:
    VoReplayParams prm_;
    bool initialized_ = false;
    static constexpr int kN = 5;   // E, N, A, B, C
    double x_[kN] = {};
    double P_[kN][kN] = {};
    double Pc_ = 0.0;   // clear-evidence variance (per axis), see the header
    void resetPosition(double e, double n);   // position + its covariance; deviation kept, cross terms zeroed
    int consec_ = 0;
    // dead-reckoned odometry (arbitrary origin) and path length per still; gated anchors so far
    std::vector<double> pe_, pn_, path_s_;
    struct Anchor { int still; double e, n; };
    std::vector<Anchor> anchors_;
};
