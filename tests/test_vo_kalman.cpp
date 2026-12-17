// VoKalmanFilter (KF-VO, the live filter since 2026-11-26). Pins: decoys outside the chi-square gate are rejected
// while correct anchors are fused (the old live Kalman fused 124/174 decoys on av2); the consensus recovery matches the
// Python reference (stills_odometry_fusion.local_consensus, loclin) to 1e-6 m; a missing VO step is an error, not a
// silent zero step; the replay file round-trips.
#include "VoKalmanFilter.hpp"
#include "test_helpers.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
VoReplayParams params(double half_m = -1.0)
{
    VoReplayParams p;
    p.sigma_a = 23.0; p.chi2 = 9.21; p.r_agree = 150.0; p.min_inliers = 16;
    p.min_support = 3; p.recover_after = 3; p.half_stills = 10; p.half_m = half_m;
    return p;
}
}  // namespace

TEST(VoKalman, DecoyRejectedCorrectAnchorFused)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    const VoStep s{10.0, 0.0, 4.0};
    auto r0 = kf.advance(nullptr, false, 0, 0, 0, 0);
    EXPECT_DOUBLE_EQ(r0.e, 0.0);
    auto r1 = kf.advance(&s, true, 1800.0, 900.0, 200, 0);   // 2 km decoy, high inliers: must be rejected
    EXPECT_TRUE(r1.rejected);
    EXPECT_NEAR(r1.e, 10.0, 1e-9);                         // odometry only
    auto r2 = kf.advance(&s, true, 25.0, 5.0, 200, 0);       // correct anchor: fused, pulls toward it
    EXPECT_FALSE(r2.rejected);
    EXPECT_GT(r2.e, 20.0);
    EXPECT_LT(r2.e, 25.0);
    auto r3 = kf.advance(&s, true, 30.0, 0.0, 15, 0);        // below min_inliers: ignored entirely
    EXPECT_FALSE(r3.had_anchor);
}

TEST(VoKalman, ConsensusMatchesPythonReference)
{
    // 6 stills, VO step (10, 0); anchors at stills 1-5 = odometry + (100, 50) + noise, still 3 a decoy.
    // Expected values from stills_odometry_fusion.local_consensus(..., half=10 / half_m=30, only=[5]).
    const double A[5][2] = {{113, 48}, {116, 51}, {900, -700}, {142, 55}, {149, 47}};
    const double expect[2][2] = {{150.34324875570837, 49.24466704569499}, {149.00000002400003, 47.00000004}};
    for (int variant = 0; variant < 2; ++variant) {
        VoKalmanFilter kf(params(variant == 0 ? -1.0 : 30.0));
        kf.initialize(0, 0);
        const VoStep s{10.0, 0.0, 4.0};
        kf.advance(nullptr, false, 0, 0, 0, 0);
        for (int i = 1; i <= 5; ++i) kf.advance(&s, true, A[i - 1][0], A[i - 1][1], 100, 0);
        double ce = 0, cn = 0;
        ASSERT_TRUE(kf.consensusAtLatest(ce, cn));
        EXPECT_NEAR(ce, expect[variant][0], 1e-6);
        EXPECT_NEAR(cn, expect[variant][1], 1e-6);
    }
}

TEST(VoKalman, RecoversFromWrongStateViaConsensus)
{
    VoKalmanFilter kf(params());
    kf.initialize(5000.0, 5000.0);                         // lost: 7 km off
    const VoStep s{10.0, 0.0, 1.0};
    kf.advance(nullptr, true, 0.0, 0.0, 100, 0);
    bool reset = false;
    for (int i = 1; i <= 4 && !reset; ++i) reset = kf.advance(&s, true, 10.0 * i, 0.0, 100, 0).reset;
    EXPECT_TRUE(reset);
    double ce, cn;
    ASSERT_TRUE(kf.consensusAtLatest(ce, cn));
    auto r = kf.advance(&s, true, 30.0, 0.0, 100, 0);       // reset fired at still 2 (position 20); still 3 is at 30
    EXPECT_FALSE(r.rejected);
    EXPECT_NEAR(r.e, 30.0, 2.0);
    EXPECT_NEAR(r.n, 0.0, 2.0);
}

TEST(VoKalman, MissingStepThrows)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    kf.advance(nullptr, false, 0, 0, 0, 0);
    EXPECT_THROW(kf.advance(nullptr, false, 0, 0, 0, 0), std::runtime_error);
}

TEST(VoKalman, ReplayFileRoundTrip)
{
    testutil::ScopedTempCwd tmp;
    {
        std::ofstream f("r.csv");
        f << "# sigma_a=23.5, chi2=9.21, r_agree=150.0, min_inliers=16, min_support=3, recover_after=3, "
             "half_stills=10, half_m=870.0\nFrame,dE,dN,Var\n1,1.5,-2.25,3.0\n2,0.5,0.25,1.0\n";
    }
    const VoReplay r = VoReplay::load("r.csv");
    EXPECT_DOUBLE_EQ(r.params.sigma_a, 23.5);
    EXPECT_DOUBLE_EQ(r.params.half_m, 870.0);
    ASSERT_EQ(r.steps.size(), 2u);
    EXPECT_DOUBLE_EQ(r.steps.at(1).dN, -2.25);
    {
        std::ofstream f("bad.csv");
        f << "# sigma_a=23.5\nFrame,dE,dN,Var\n";
    }
    EXPECT_THROW(VoReplay::load("bad.csv"), std::runtime_error);
}

// Compass-deviation states (v3, 2026-12-15): beta(h) = A + B sin h + C cos h learned from the anchors.
namespace {
VoKalmanFilter::Result runDeviation(VoKalmanFilter& kf, VoKalmanFilter::Result* at6)
{
    // 6 stills at compass 160 deg, then 6 at -30 deg, 80 m steps along the heading.
    struct A { int i; double e, n; };
    const A anchors[] = {{2, 29.83, -155.215}, {4, 53.66, -313.431}, {5, 53.575, -392.539}, {8, -12.744, -339.518},
                         {10, -102.977, -207.39}};
    VoKalmanFilter::Result r;
    for (int i = 0; i < 12; ++i) {
        const double h = (i - 1 < 6 ? 160.0 : -30.0) * M_PI / 180.0;
        const VoStep s{80.0 * std::sin(h), 80.0 * std::cos(h), 150.0, h};
        const A* a = nullptr;
        for (const A& x : anchors) if (x.i == i) a = &x;
        r = kf.advance(i ? &s : nullptr, a != nullptr, a ? a->e : 0, a ? a->n : 0, 100, 0);
        if (i == 6 && at6) *at6 = r;
    }
    return r;
}
VoReplayParams deviationParams()
{
    VoReplayParams p = params();
    p.dev_sd_a = 4.0 * M_PI / 180.0; p.dev_sd_bc = 12.0 * M_PI / 180.0; p.dev_q = 1e-7;
    return p;
}
}  // namespace

TEST(VoKalman, CompassDeviationMatchesPythonReference)
{
    // Expected values from scripts/kfvo_deviation_v3.py run_v3 on the same steps and anchors.
    VoKalmanFilter kf(deviationParams());
    kf.initialize(0, 0);
    VoKalmanFilter::Result r6;
    const auto r = runDeviation(kf, &r6);
    EXPECT_NEAR(r6.e, 76.84766865346897, 1e-6);
    EXPECT_NEAR(r6.n, -471.4905568036456, 1e-6);
    EXPECT_NEAR(r.e, -151.47433832680446, 1e-6);
    EXPECT_NEAR(r.n, -143.76385616055805, 1e-6);
    const auto abc = kf.deviation();
    EXPECT_NEAR(abc[0], -0.026665101826040975, 1e-9);
    EXPECT_NEAR(abc[1], -0.03552432764959401, 1e-9);
    EXPECT_NEAR(abc[2], 0.12541366721631445, 1e-9);
}

TEST(VoKalman, CompassDeviationOffIgnoresHeadingAndOnRequiresIt)
{
    VoKalmanFilter off(params());
    off.initialize(0, 0);
    off.advance(nullptr, false, 0, 0, 0, 0);
    const VoStep no_heading{10.0, 0.0, 4.0};
    EXPECT_NEAR(off.advance(&no_heading, false, 0, 0, 0, 0).e, 10.0, 1e-12);
    VoKalmanFilter on(deviationParams());
    on.initialize(0, 0);
    on.advance(nullptr, false, 0, 0, 0, 0);
    EXPECT_THROW(on.advance(&no_heading, false, 0, 0, 0, 0), std::runtime_error);   // replayed steps carry no heading
}

TEST(VoKalman, ResetKeepsLearnedDeviation)
{
    VoKalmanFilter kf(deviationParams());
    kf.initialize(0, 0);
    runDeviation(kf, nullptr);
    const auto before = kf.deviation();
    const double h = -30.0 * M_PI / 180.0;
    const VoStep s{80.0 * std::sin(h), 80.0 * std::cos(h), 150.0, h};
    bool reset = false;
    for (int i = 1; i <= 6 && !reset; ++i)   // anchors follow the odometry 3 km away: rejected, then consensus reset
        reset = kf.advance(&s, true, 3000.0 + s.dE * i, 3000.0 + s.dN * i, 100, 0).reset;
    ASSERT_TRUE(reset);
    const auto after = kf.deviation();
    for (int k = 0; k < 3; ++k) EXPECT_DOUBLE_EQ(after[k], before[k]);
}

// ---------------------------------------------------------------- clear-evidence UNCERTAIN flag (2026-12-17)
// Pins the C++ port of scripts/clear_evidence_flag_design.py (run_with_pc + flag), whose pre-registered design run
// passed: Pc starts at P and grows like P, shrinks only on ACCEPTED CLEAR anchors (runner-up / inliers < 0.5) with the
// gain the filter really applied, never on ambiguous or rejected ones, and a reset never restores confidence. The flag
// is report-only (positions independent of it) and off with the compass deviation.
namespace {
double sq(double v) { return v * v; }
const double kSa = 23.0, kSa2 = kSa * kSa;   // params().sigma_a
}  // namespace

TEST(VoKalmanFlag, StartsAtPAndGrowsLikeP)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    auto r0 = kf.advance(nullptr, false, 0, 0, 0, 0);
    ASSERT_TRUE(r0.flag_on);
    EXPECT_NEAR(r0.sqrt_p, kSa, 1e-12);
    EXPECT_NEAR(r0.sqrt_pc, kSa, 1e-12);
    const VoStep s{10.0, 0.0, 50.0};
    auto r1 = kf.advance(&s, false, 0, 0, 0, 0);
    EXPECT_NEAR(sq(r1.sqrt_pc), kSa2 + 50.0, 1e-9);
    EXPECT_NEAR(sq(r1.sqrt_p), kSa2 + 50.0, 1e-9);
}

TEST(VoKalmanFlag, EqualsPWhenEveryAnchorIsClear)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    const VoStep s{10.0, 0.0, 40.0};
    kf.advance(nullptr, false, 0, 0, 0, 0);
    for (int i = 1; i <= 20; ++i) {
        auto r = kf.advance(&s, i % 3 != 0, 10.0 * i + (i % 2 ? 4.0 : -3.0), (i % 2 ? -2.0 : 5.0), 100, 0);
        ASSERT_FALSE(r.rejected);
        EXPECT_NEAR(r.sqrt_pc, r.sqrt_p, 1e-9 * r.sqrt_p) << "still " << i;
    }
}

TEST(VoKalmanFlag, AmbiguousAcceptedAnchorShrinksPButNotPc)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    kf.advance(nullptr, false, 0, 0, 0, 0);
    const VoStep s{10.0, 0.0, 60.0};
    auto r = kf.advance(&s, true, 12.0, 1.0, 100, 50);   // ratio exactly 0.5 = ambiguous (clear is strictly < 0.5)
    ASSERT_FALSE(r.rejected);
    EXPECT_LT(sq(r.sqrt_p), kSa2 + 60.0);                // P shrank
    EXPECT_NEAR(sq(r.sqrt_pc), kSa2 + 60.0, 1e-9);       // Pc did not
    r = kf.advance(&s, true, 21.0, 0.0, 100, 99);         // ratio 0.99: still ambiguous (int / int would say 0 = clear)
    EXPECT_NEAR(sq(r.sqrt_pc), kSa2 + 120.0, 1e-9);
}

TEST(VoKalmanFlag, ClearAnchorUsesTheGainTheFilterApplied)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    kf.advance(nullptr, false, 0, 0, 0, 0);
    const VoStep s{10.0, 0.0, 60.0};
    VoKalmanFilter::Result r{};
    for (int i = 1; i <= 4; ++i) r = kf.advance(&s, true, 10.0 * i, 0.0, 100, 80);   // ambiguous: P << Pc
    ASSERT_GT(r.sqrt_pc, 2.0 * r.sqrt_p);
    const double P = sq(r.sqrt_p) + 60.0, Pc = sq(r.sqrt_pc) + 60.0;   // after the next predict
    const double k = P / (P + kSa2);
    r = kf.advance(&s, true, 50.0, 0.0, 100, 49);         // ratio 0.49: clear
    ASSERT_FALSE(r.rejected);
    EXPECT_NEAR(sq(r.sqrt_pc), sq(1 - k) * Pc + sq(k) * kSa2, 1e-9);
    EXPECT_NEAR(sq(r.sqrt_p), (1 - k) * P, 1e-9);
}

TEST(VoKalmanFlag, RejectedAnchorLeavesPcAndResetNeverRestoresConfidence)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    const VoStep s{80.0, 0.0, 150.0};
    auto prev = kf.advance(nullptr, false, 0, 0, 0, 0);
    bool reset = false;
    for (int i = 1; i <= 6 && !reset; ++i) {   // anchors follow the odometry 3 km away: rejected, then consensus reset
        auto r = kf.advance(&s, true, 3000.0 + s.dE * i, 3000.0, 100, 0);
        const double pc_pred = sq(prev.sqrt_pc) + 150.0;
        if (r.reset) {
            reset = true;
            EXPECT_NEAR(sq(r.sqrt_p), kSa2, 1e-9);
            EXPECT_NEAR(sq(r.sqrt_pc), std::max(pc_pred, kSa2), 1e-9);
        } else {
            ASSERT_TRUE(r.rejected);
            EXPECT_NEAR(sq(r.sqrt_pc), pc_pred, 1e-9);
        }
        prev = r;
    }
    ASSERT_TRUE(reset);
}

TEST(VoKalmanFlag, PositionsDoNotDependOnTheRunnerUp)
{
    VoKalmanFilter a(params()), b(params());
    a.initialize(0, 0); b.initialize(0, 0);
    a.advance(nullptr, false, 0, 0, 0, 0); b.advance(nullptr, false, 0, 0, 0, 0);
    const VoStep s{10.0, 0.0, 40.0};
    for (int i = 1; i <= 15; ++i) {
        const double ze = 10.0 * i + 6.0 * std::sin(i), zn = 4.0 * std::cos(i);
        auto ra = a.advance(&s, true, ze, zn, 100, 0), rb = b.advance(&s, true, ze, zn, 100, 100);
        EXPECT_DOUBLE_EQ(ra.e, rb.e);
        EXPECT_DOUBLE_EQ(ra.n, rb.n);
        EXPECT_DOUBLE_EQ(ra.sqrt_p, rb.sqrt_p);
    }
}

TEST(VoKalmanFlag, ThresholdAndR95)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    auto r = kf.advance(nullptr, false, 0, 0, 0, 0);
    EXPECT_FALSE(r.uncertain);                            // sqrt(Pc) == sigma_a: not above it
    EXPECT_NEAR(r.r95, std::sqrt(5.991 * 2.0 * kSa2), 1e-9);
    const VoStep s{10.0, 0.0, 1.0};
    r = kf.advance(&s, false, 0, 0, 0, 0);
    EXPECT_TRUE(r.uncertain);                             // any growth without a clear anchor crosses sigma_a
}

TEST(VoKalmanFlag, OffWithCompassDeviation)
{
    VoKalmanFilter kf(deviationParams());
    kf.initialize(0, 0);
    auto r = kf.advance(nullptr, false, 0, 0, 0, 0);
    EXPECT_FALSE(r.flag_on);
    EXPECT_TRUE(std::isnan(r.sqrt_pc));
    EXPECT_TRUE(std::isnan(r.r95));
}

TEST(VoKalmanFlag, MatchesThePythonDesignRunOnFlight10)
{
    // tests/fixtures/make_kfvo_flag_fixture.py: scripts/clear_evidence_flag_design.py on flight 10's own anchors,
    // runner-ups and live VO steps (144 stills, 22 ambiguous anchors, 25 rejected, 2 resets).
    std::ifstream f(std::string(DRONENAV_FIXTURE_DIR) + "/kfvo_flag_flight10.csv");
    ASSERT_TRUE(f.good()) << "missing fixture kfvo_flag_flight10.csv";
    std::string line;
    std::getline(f, line);
    VoReplayParams p = params();
    auto val = [&](const std::string& key) {
        const auto at = line.find(key + "=");
        if (at == std::string::npos) throw std::runtime_error("fixture header lacks " + key);
        return std::stod(line.substr(at + key.size() + 1));
    };
    p.sigma_a = val("sigma_a"); p.chi2 = val("chi2"); p.r_agree = val("r_agree");
    p.min_inliers = static_cast<int>(val("min_inliers")); p.min_support = static_cast<int>(val("min_support"));
    p.recover_after = static_cast<int>(val("recover_after")); p.half_stills = static_cast<int>(val("half_stills"));
    p.half_m = -1.0;
    std::getline(f, line);   // column names
    VoKalmanFilter kf(p);
    int n = 0, resets = 0, uncertain = 0;
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string c;
        std::vector<double> v;
        while (std::getline(ss, c, ',')) v.push_back(std::stod(c));
        ASSERT_EQ(v.size(), 13u);
        if (n == 0) kf.initialize(v[9], v[10]);
        const VoStep s{v[1], v[2], v[3]};
        auto r = kf.advance(n ? &s : nullptr, v[4] > 0.5, v[5], v[6], static_cast<int>(v[7]), static_cast<int>(v[8]));
        EXPECT_NEAR(r.e, v[9], 1e-6) << "still " << n;
        EXPECT_NEAR(r.n, v[10], 1e-6) << "still " << n;
        EXPECT_NEAR(sq(r.sqrt_p), v[11], 1e-9 * v[11]) << "still " << n;
        EXPECT_NEAR(sq(r.sqrt_pc), v[12], 1e-9 * v[12]) << "still " << n;
        resets += r.reset; uncertain += r.uncertain;
        ++n;
    }
    EXPECT_EQ(n, 144);
    EXPECT_EQ(resets, 2);
    EXPECT_GT(uncertain, 0);
}
