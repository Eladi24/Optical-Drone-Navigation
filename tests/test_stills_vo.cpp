// C++ stills VO (StillsVisualOdometry, 2026-11-29). Pins: the step model equals the Python reference
// (stills_odometry_fusion.predict_steps(prior="steplen", causal_fallback=True) + step_var) to 1e-9 m; pair registration
// recovers a known similarity; the previous still's features survive the frame buffer being overwritten in place (the
// stale-cache failure mode); a featureless pair is a FAILED pair, never a fused zero step; the sensor track keys on the
// filename (not `num`) and refuses an AGL file that lacks a still.
#include "StillsVisualOdometry.hpp"
#include "test_helpers.hpp"
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <fstream>

namespace {
VoCalibration designCalibration()
{
    // CSV Files/stills_vo_calibration.json W and Images/causal_fusion/noise_model.json (frozen 2026-11-26).
    VoCalibration c;
    const double W[4][2] = {{0.08741963713985493, 0.9085991580521614}, {-0.958607765006068, 0.09220143068925468},
                            {0.005426225417208975, 0.857155727891827}, {-0.8318258162798235, 0.0646442977333421}};
    for (int r = 0; r < 4; ++r) for (int k = 0; k < 2; ++k) c.W[r][k] = W[r][k];
    c.k_ok = 0.1619049214439789;  c.s0_ok = 1.7535344392570649;
    c.k_fail = 0.35710893920301623; c.s0_fail = 3.5963351745629843;
    return c;
}
StillSensors sens(double agl, double om_deg, double ka_deg, double hdg_deg)
{
    const double d = M_PI / 180.0;
    return {agl, om_deg * d, ka_deg * d, hdg_deg * d};
}
}  // namespace

TEST(StillsVo, StepModelMatchesPythonReference)
{
    const std::vector<StillSensors> s = {sens(400, 1.0, 0.0, 10), sens(410, -2.0, 1.5, 12), sens(405, 0.5, -1.0, 190),
                                         sens(420, 3.0, 0.5, 185), sens(415, 0.0, 2.0, 90), sens(400, -1.0, 0.0, 95),
                                         sens(395, 2.0, -0.5, 270)};
    const bool ok[6] = {false, true, true, false, true, false};
    const double d[6][2] = {{0, 0}, {120.5, -850.25}, {-30.0, 900.0}, {0, 0}, {400.0, -600.0}, {0, 0}};
    // python: predict_steps(S, calib, prior="steplen", causal_fallback=True) and step_var, same inputs
    const double expect[6][3] = {{0.0, 0.0, 12.933626687798972},
                                 {37.777553085213015, 94.2469037677722, 273.3231135710814},
                                 {-5.030347519562962, 99.35960725961385, 262.52362924971294},
                                 {-8.760162014935307, -100.12911001137404, 1301.2831563767807},
                                 {75.70038135541374, -25.23877129418876, 169.98859226819397},
                                 {99.10828565751314, -8.670851456521333, 1275.1474122319653}};
    VoStepModel m(designCalibration());
    for (int i = 0; i < 6; ++i) {
        VoPair p;
        p.registered = ok[i]; p.ok = ok[i]; p.disp_x = d[i][0]; p.disp_y = d[i][1];
        const VoStep st = m.step(s[i], s[i + 1], p, 3976.0);
        EXPECT_NEAR(st.dE, expect[i][0], 1e-9) << "pair " << i;
        EXPECT_NEAR(st.dN, expect[i][1], 1e-9) << "pair " << i;
        EXPECT_NEAR(st.var, expect[i][2], 1e-7) << "pair " << i;
    }
}

TEST(StillsVo, RegistrationRecoversKnownSimilarity)
{
    const cv::Mat a = testutil::makeTexture(640, 480, 21);
    cv::Mat ga;
    cv::cvtColor(a, ga, cv::COLOR_BGR2GRAY);
    // B = A warped by M (A -> B pixel coordinates): 4 deg rotation about (300, 200), then a (35, -22) px shift.
    cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(300, 200), 4.0, 1.0);
    M.at<double>(0, 2) += 35.0;
    M.at<double>(1, 2) -= 22.0;
    cv::Mat gb;
    cv::warpAffine(ga, gb, M, ga.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    VoFeatureExtractor ex;
    const VoPair p = registerVoPair(ex.extract(ga, 4 * ga.cols), ex.extract(gb, 4 * gb.cols));
    ASSERT_TRUE(p.ok) << "inliers " << p.inliers;
    // Expected: the point of A that lands on B's centre = M^-1(c), minus c, times the 4x full-res factor.
    cv::Mat Mi;
    cv::invertAffineTransform(M, Mi);
    const double cx = ga.cols / 2.0, cy = ga.rows / 2.0;
    const double px = Mi.at<double>(0, 0) * cx + Mi.at<double>(0, 1) * cy + Mi.at<double>(0, 2);
    const double py = Mi.at<double>(1, 0) * cx + Mi.at<double>(1, 1) * cy + Mi.at<double>(1, 2);
    EXPECT_NEAR(p.disp_x, 4 * (px - cx), 4 * 0.5);
    EXPECT_NEAR(p.disp_y, 4 * (py - cy), 4 * 0.5);
    EXPECT_NEAR(p.rot_deg, -4.0, 0.1);   // getRotationMatrix2D's positive angle is counter-clockwise on screen
    EXPECT_NEAR(p.scale, 1.0, 0.005);
}

TEST(StillsVo, PreviousFeaturesSurviveBufferReuse)
{
    // The live loop decodes every frame into the SAME buffer (usually the same address). The previous still's
    // features must be an owned copy, or pair k would register frame k against itself.
    const cv::Mat a = testutil::makeTexture(640, 480, 31);
    cv::Mat ga, gb;
    cv::cvtColor(a, ga, cv::COLOR_BGR2GRAY);
    const cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, 30, 0, 1, 12);
    cv::warpAffine(ga, gb, shift, ga.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    VoFeatureExtractor ex;
    cv::Mat buf = ga.clone();
    const VoFeatures fa = ex.extract(buf, 4 * buf.cols);
    gb.copyTo(buf);                                  // same buffer, new content
    const VoFeatures fb = ex.extract(buf, 4 * buf.cols);
    const VoPair p = registerVoPair(fa, fb);
    ASSERT_TRUE(p.ok);
    EXPECT_NEAR(p.disp_x, -4 * 30.0, 4 * 0.5);       // a real 30 px shift, not a zero self-match
    EXPECT_NEAR(p.disp_y, -4 * 12.0, 4 * 0.5);
}

TEST(StillsVo, FeaturelessPairFailsAndIsNotAZeroStepFusedAsReal)
{
    const cv::Mat flat(480, 640, CV_8UC1, cv::Scalar(128));
    VoFeatureExtractor ex;
    const VoPair p = registerVoPair(ex.extract(flat, 2560), ex.extract(flat, 2560));
    EXPECT_FALSE(p.registered);
    EXPECT_FALSE(p.ok);
    VoStepModel m(designCalibration());
    const VoStep st = m.step(sens(400, 0, 0, 0), sens(400, 0, 0, 0), p, 2560);
    EXPECT_DOUBLE_EQ(st.dE, 0.0);   // no ok pair yet: the declared zero step...
    EXPECT_NEAR(st.var, 3.5963351745629843 * 3.5963351745629843, 1e-9);   // ...with the vo_fail variance
}

// 2026-12-14 silent-data bug: before the first ok VO pair a zero step added only s0_fail^2 of variance, so KF-VO's P
// claimed ~45 m while flight 08 flew 9.3 km over open water. The blind-start bound grows it like a disc of radius
// v_max * T (T = seconds since the first still), telescoping over the steps.
TEST(StillsVo, BlindStartVarianceGrowsWithElapsedTimeSquared)
{
    auto at = [](double t) { StillSensors x = sens(500, 0, 0, 90); x.time_s = t; return x; };
    VoPair fail;                                     // not registered, not ok
    VoStepModel m(designCalibration());
    const double v2 = stillsvo::kBlindMaxSpeed * stillsvo::kBlindMaxSpeed / 4.0;
    double sum = 0;
    const double t[4] = {0, 4, 8, 12};
    for (int i = 0; i < 3; ++i) {
        const VoStep st = m.step(at(t[i]), at(t[i + 1]), fail, 3976.0);
        EXPECT_DOUBLE_EQ(st.dE, 0.0);                // still a zero step: only the variance changes
        EXPECT_NEAR(st.var, v2 * (t[i + 1] * t[i + 1] - t[i] * t[i]), 1e-9) << "step " << i;
        sum += st.var;
    }
    EXPECT_NEAR(sum, (stillsvo::kBlindMaxSpeed * 12) * (stillsvo::kBlindMaxSpeed * 12) / 4.0, 1e-6);   // (v T)^2 / 4

    VoPair ok;                                       // after the first ok pair the bound no longer applies
    ok.registered = ok.ok = true; ok.disp_x = 0; ok.disp_y = -800;
    m.step(at(12), at(16), ok, 3976.0);
    const VoStep after = m.step(at(16), at(20), fail, 3976.0);
    const double u = std::hypot(after.dE, after.dN);
    EXPECT_GT(u, 0.0);                               // the steplen prior
    EXPECT_NEAR(after.var, 0.35710893920301623 * 0.35710893920301623 * u * u + 3.5963351745629843 * 3.5963351745629843,
                1e-9);

    VoCalibration off = designCalibration();         // DRONENAV_NO_BLIND_BOUND: the previous behaviour, exactly
    off.blind_vmax = 0.0;
    VoStepModel m0(off);
    EXPECT_NEAR(m0.step(at(0), at(4), fail, 3976.0).var, 3.5963351745629843 * 3.5963351745629843, 1e-12);
}

TEST(StillsVo, SensorTrackKeysOnFilenameAndChecksAgl)
{
    testutil::ScopedTempCwd tmp;
    {
        std::ofstream f("08.csv");
        f << "num,filename,date,lat,lon,height,Omega,Kappa,Phi1,Phi2\n"
          << "220,08_0220.JPG,2024-01-01T00:00:00,1,2,500,1.0,-2.0,90,90\n"
          << "261,08_0221.JPG,2024-01-01T00:00:03,1,2,510,0,0,180,180\n";   // num jumps, filenames do not
    }
    auto t = loadStillSensorTrack("08.csv", "no_agl.csv");
    ASSERT_EQ(t.size(), 2u);
    EXPECT_EQ(t[1].num, 261);
    EXPECT_EQ(t[1].video_idx, 220);              // filename number - 1, never num - 1
    EXPECT_DOUBLE_EQ(t[0].s.agl_m, 500.0);       // no AGL file -> telemetry height
    EXPECT_NEAR(t[0].s.omega_rad, M_PI / 180.0, 1e-12);
    EXPECT_NEAR(t[1].s.heading_rad, M_PI, 1e-12);
    EXPECT_DOUBLE_EQ(t[0].s.time_s, 0.0);           // capture clock, seconds since the first still
    EXPECT_DOUBLE_EQ(t[1].s.time_s, 3.0);
    {
        std::ofstream a("agl.csv");
        a << "Num,Height,Terrain,AGL\n220,500,100,400\n";   // lacks 261
    }
    EXPECT_THROW(loadStillSensorTrack("08.csv", "agl.csv"), std::runtime_error);
    {
        std::ofstream a("agl.csv");
        a << "Num,Height,Terrain,AGL\n220,500,100,400\n261,510,100,410\n";
    }
    t = loadStillSensorTrack("08.csv", "agl.csv");
    EXPECT_DOUBLE_EQ(t[1].s.agl_m, 410.0);
}

TEST(StillsVo, CalibrationLoadsJsonAndRefusesMissingFiles)
{
    testutil::ScopedTempCwd tmp;
    {
        std::ofstream c("calib.json");
        c << "{\"W\": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], \"flights\": [\"01\"]}";
        std::ofstream n("noise.json");
        n << "{\"sigma_a\": 23.0, \"vo_ok\": {\"k\": 0.16, \"s0\": 1.75, \"n\": 10}, "
             "\"vo_fail\": {\"k\": 0.36, \"s0\": 3.6, \"n\": 5}}";
    }
    const VoCalibration c = VoCalibration::load("calib.json", "noise.json");
    EXPECT_DOUBLE_EQ(c.W[3][1], 8.0);
    EXPECT_DOUBLE_EQ(c.W[1][0], 3.0);
    EXPECT_DOUBLE_EQ(c.s0_fail, 3.6);
    EXPECT_THROW(VoCalibration::load("missing.json", "noise.json"), std::runtime_error);
}

// Compass deviation (2026-12-15): AerialVL telemetry holds a constant 90 deg placeholder. Learning a "compass" error from
// it would be silently wrong, so Main refuses has_compass on such a track.
TEST(StillsVo, PlaceholderHeadingIsNotACompass)
{
    std::vector<StillRecord> track(3);
    for (auto& r : track) r.s.heading_rad = M_PI / 2;
    EXPECT_TRUE(headingIsConstant(track));
    track[2].s.heading_rad += 0.01;
    EXPECT_FALSE(headingIsConstant(track));
}

TEST(StillsVo, StepCarriesTheFromStillHeading)
{
    VoStepModel m(designCalibration());
    StillSensors a = sens(400, 0, 0, 0), b = sens(400, 0, 0, 0);
    a.heading_rad = 0.5; b.heading_rad = 2.5;
    EXPECT_DOUBLE_EQ(m.step(a, b, VoPair{}, 2560).heading, 0.5);
}

TEST(StillsVo, CompassDeviationParametersLoadOrThrow)
{
    testutil::ScopedTempCwd tmp;
    { std::ofstream f("d.json"); f << "{\"sA\": 0.07, \"sBC\": 0.22, \"q\": 1e-21}"; }
    VoReplayParams p;
    EXPECT_FALSE(p.deviationOn());
    loadCompassDeviation("d.json", p);
    EXPECT_TRUE(p.deviationOn());
    EXPECT_DOUBLE_EQ(p.dev_sd_bc, 0.22);
    { std::ofstream f("bad.json"); f << "{\"sA\": 0.07}"; }
    EXPECT_THROW(loadCompassDeviation("bad.json", p), std::runtime_error);
    EXPECT_THROW(loadCompassDeviation("missing.json", p), std::runtime_error);
}
