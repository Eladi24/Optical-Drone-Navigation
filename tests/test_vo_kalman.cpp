// VoKalmanFilter (KF-VO, the live filter since 2026-11-26). Pins: decoys outside the chi-square gate are rejected
// while correct anchors are fused (the old live Kalman fused 124/174 decoys on av2); the consensus recovery matches the
// Python reference (stills_odometry_fusion.local_consensus, loclin) to 1e-6 m; a missing VO step is an error, not a
// silent zero step; the replay file round-trips.
#include "VoKalmanFilter.hpp"
#include "test_helpers.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <fstream>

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
    auto r0 = kf.advance(nullptr, false, 0, 0, 0);
    EXPECT_DOUBLE_EQ(r0.e, 0.0);
    auto r1 = kf.advance(&s, true, 1800.0, 900.0, 200);   // 2 km decoy, high inliers: must be rejected
    EXPECT_TRUE(r1.rejected);
    EXPECT_NEAR(r1.e, 10.0, 1e-9);                         // odometry only
    auto r2 = kf.advance(&s, true, 25.0, 5.0, 200);       // correct anchor: fused, pulls toward it
    EXPECT_FALSE(r2.rejected);
    EXPECT_GT(r2.e, 20.0);
    EXPECT_LT(r2.e, 25.0);
    auto r3 = kf.advance(&s, true, 30.0, 0.0, 15);        // below min_inliers: ignored entirely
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
        kf.advance(nullptr, false, 0, 0, 0);
        for (int i = 1; i <= 5; ++i) kf.advance(&s, true, A[i - 1][0], A[i - 1][1], 100);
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
    kf.advance(nullptr, true, 0.0, 0.0, 100);
    bool reset = false;
    for (int i = 1; i <= 4 && !reset; ++i) reset = kf.advance(&s, true, 10.0 * i, 0.0, 100).reset;
    EXPECT_TRUE(reset);
    double ce, cn;
    ASSERT_TRUE(kf.consensusAtLatest(ce, cn));
    auto r = kf.advance(&s, true, 30.0, 0.0, 100);       // reset fired at still 2 (position 20); still 3 is at 30
    EXPECT_FALSE(r.rejected);
    EXPECT_NEAR(r.e, 30.0, 2.0);
    EXPECT_NEAR(r.n, 0.0, 2.0);
}

TEST(VoKalman, MissingStepThrows)
{
    VoKalmanFilter kf(params());
    kf.initialize(0, 0);
    kf.advance(nullptr, false, 0, 0, 0);
    EXPECT_THROW(kf.advance(nullptr, false, 0, 0, 0), std::runtime_error);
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
