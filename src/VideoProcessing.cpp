#include "StageProfiler.hpp"
#include <cstdlib>
#include <stdexcept>
#include <chrono>
#include "VideoProcessing.hpp"
#include "NavigationView.hpp"
#include "CoordinateUtils.hpp"
#include "Visualization.hpp"
#include "EdgeProcessor.hpp"
#include "OpticalFlowTracker.hpp"
#include "VoKalmanFilter.hpp"
#include <memory>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <limits>
#include <sstream>
#include <sys/stat.h>

namespace {
// Width of the live window's progress sidebar for a NavigationView image. Its text scales with its width and
// needs ~1.6x that width in height, so it is capped by the view's height too (a very wide view otherwise gave a
// sidebar whose text ran off the bottom).
int navSidebarWidth(const cv::Mat& view)
{
    return std::max(360, std::min(static_cast<int>(view.cols * 0.16), static_cast<int>(view.rows / 1.6)));
}
}  // namespace

ReferenceGridGeometry footprintMatchedCropGeometry(int frame_width_px, int frame_height_px, double frame_gsd,
                                                   int frozen_crop_meters, int frozen_spacing_meters,
                                                   double min_ratio)
{
    const double footprint_m = std::min(frame_width_px, frame_height_px) * frame_gsd;
    if (!(footprint_m > 0.0) || footprint_m >= min_ratio * frozen_crop_meters)
        return {frozen_crop_meters, frozen_spacing_meters};
    const int crop = std::max(1, static_cast<int>(std::lround(footprint_m)));
    const int spacing = std::max(1, static_cast<int>(std::lround(
        static_cast<double>(frozen_spacing_meters) * crop / frozen_crop_meters)));
    return {crop, spacing};
}

cv::Mat headingPrewarpCrop(const cv::Mat& frame, const cv::Point2f& centre, int take, double heading_deg)
{
    // -heading: rotating by the compass heading's negative turns the frame north-up
    // (UAV-VisLoc Phi1, verified 2026-11-18 by an angle sweep; see processVideoNavigation).
    cv::Mat rot_matrix = cv::getRotationMatrix2D(centre, -heading_deg, 1.0);
    rot_matrix.at<double>(0, 2) += take / 2.0 - centre.x;   // crop centre -> output centre
    rot_matrix.at<double>(1, 2) += take / 2.0 - centre.y;
    cv::Mat rotated_crop;
    cv::warpAffine(frame, rotated_crop, rot_matrix, cv::Size(take, take),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    return rotated_crop;
}

cv::Rect referenceCropRect(const cv::Point& centre_px, int crop_size_px, const cv::Size& map_size)
{
    cv::Rect crop_rect(centre_px.x - crop_size_px / 2, centre_px.y - crop_size_px / 2, crop_size_px, crop_size_px);
    crop_rect &= cv::Rect(0, 0, map_size.width, map_size.height);
    if (crop_rect.width > crop_size_px * 0.5 && crop_rect.height > crop_size_px * 0.5) return crop_rect;
    return cv::Rect();
}

std::vector<ReferenceCrop> generateReferenceCropsGrid(
    const cv::Mat &map,
    double center_lat, double center_lng,
    int center_x, int center_y,
    double mpp,
    double meters_per_degree_lat,
    double meters_per_degree_lng,
    int grid_spacing_meters,
    int crop_size_meters)
{
    std::vector<ReferenceCrop> crops;

    int crop_size_px = static_cast<int>(std::round(crop_size_meters / mpp));

    double map_width_meters  = map.cols * mpp;
    double map_height_meters = map.rows * mpp;

    // map_width (columns/x) is a LONGITUDE extent -> convert with
    // meters_per_degree_LNG; map_height (rows/y) is a LATITUDE extent ->
    // convert with meters_per_degree_LAT. These were previously swapped
    // (width divided by the lat constant, height by the lng constant) --
    // harmless near the equator where the two constants are close, but at
    // higher latitudes meters_per_degree_lng shrinks (by cos(lat)) while
    // meters_per_degree_lat stays fixed at 111320, so the swap understated
    // the longitude search range and overstated the latitude range. Found
    // via UAV-VisLoc validation (~32 deg N): understated the map's true
    // east/west extent by ~686m on each side, meaning grid points were never
    // even generated for real, in-bounds map area near those edges.
    double half_width_deg_lng  = (map_width_meters  / 2.0) / meters_per_degree_lng;
    double half_height_deg_lat = (map_height_meters / 2.0) / meters_per_degree_lat;

    double min_lat = center_lat - half_height_deg_lat;
    double max_lat = center_lat + half_height_deg_lat;
    double min_lng = center_lng - half_width_deg_lng;
    double max_lng = center_lng + half_width_deg_lng;

    double grid_spacing_lat = grid_spacing_meters / meters_per_degree_lat;
    double grid_spacing_lng = grid_spacing_meters / meters_per_degree_lng;

    std::cout << "\n📐 Generating reference crop grid:" << std::endl;
    std::cout << "   Grid spacing: " << grid_spacing_meters << "m" << std::endl;
    std::cout << "   Crop size: "    << crop_size_meters << "m (" << crop_size_px << "px)" << std::endl;
    std::cout << "   Map coverage: " << std::fixed << std::setprecision(1)
              << map_width_meters << "m × " << map_height_meters << "m" << std::endl;
    // std::fixed/setprecision are sticky on std::cout -- reset immediately so
    // this doesn't silently truncate unrelated prints later in the same run
    // (bit us once already: a later coordinate print showed (32.8, 35.0)
    // instead of the real (32.82775, 34.99480) purely from this leaking).
    std::cout << std::defaultfloat << std::setprecision(6);

    int crop_count = 0;

    for (double lat = min_lat; lat <= max_lat; lat += grid_spacing_lat) {
        for (double lng = min_lng; lng <= max_lng; lng += grid_spacing_lng) {
            cv::Point pixel = CoordinateUtils::latLngToPixel(
                lat, lng, center_lat, center_lng,
                center_x, center_y, mpp,
                meters_per_degree_lat, meters_per_degree_lng);

            const cv::Rect crop_rect = referenceCropRect(pixel, crop_size_px, map.size());
            if (!crop_rect.empty()) {
                crops.push_back(ReferenceCrop({lat, lng}, map(crop_rect).clone()));
                ++crop_count;
            }
        }
    }

    std::cout << "   ✓ Generated " << crop_count << " reference crops" << std::endl;
    return crops;
}

void processVideoNavigation(
    const std::string &video_path,
    const cv::Mat &reference_map,
    const std::vector<ReferenceCrop> &reference_crops,
    double center_lat, double center_lng,
    int center_x, int center_y,
    double mpp,
    double meters_per_degree_lat,
    double meters_per_degree_lng,
    PositionAlgorithm algorithm,
    const std::string &location_name,
    const std::string &video_name,
    double video_frame_gsd,
    int frame_skip,
    std::pair<double, double> initial_position,
    int start_frame_idx,
    int x_offset,
    int y_offset,
    const cv::Mat &feature_mask,
    const std::vector<double> *frame_times_sec,
    const std::vector<std::pair<double, double>> *ground_truth_path,
    bool use_particle_filter,
    int max_frames_to_process,
    const std::vector<double> *frame_headings_deg,
    int reference_crop_meters,
    const LiveVoSource *live_vo)
{
    // =========================================================================
    // INITIALIZATION
    // =========================================================================
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "🎥 VIDEO-BASED NAVIGATION" << std::endl;
    std::cout << "   Location: " << location_name << "  |  Video: " << video_name << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    cv::VideoCapture video(video_path);
    if (!video.isOpened()) {
        std::cerr << "❌ Could not open: " << video_path << std::endl;
        return;
    }

    int    total_frames = static_cast<int>(video.get(cv::CAP_PROP_FRAME_COUNT));
    double fps          = video.get(cv::CAP_PROP_FPS);
    int    video_width  = static_cast<int>(video.get(cv::CAP_PROP_FRAME_WIDTH));
    int    video_height = static_cast<int>(video.get(cv::CAP_PROP_FRAME_HEIGHT));

    // std::fixed/setprecision are sticky on cout. Several later prints in this
    // function (frame progress, outlier %, avg confidence) use bare
    // setprecision(N) without their own std::fixed, implicitly assuming fixed
    // notation is already active -- without it, setprecision(N) means "N
    // significant digits" instead of "N decimal places," and any value with
    // more digits than that forces scientific notation (e.g. innovation=1125
    // prints as "1e+03"). Setting std::fixed here once, for the rest of this
    // function, is more robust than fixing each print site individually --
    // every later cout print here (percentages, confidence, innovation in
    // metres, lat/lng) is normal-magnitude and reads fine in fixed notation.
    std::cout << "\n📊 Video: " << video_width << "×" << video_height
              << "  " << total_frames << " frames  " << fps << " fps  "
              << std::fixed << std::setprecision(1) << (total_frames / fps) << "s"
              << std::setprecision(6)
              << "  (processing every " << frame_skip << " frame(s))" << std::endl;

    // =========================================================================
    // OPTICAL-FLOW BRANCH — dedicated Haifa pipeline
    // =========================================================================
    const bool use_optical_flow = (algorithm == PositionAlgorithm::OPTICAL_FLOW);

    // Build a combined feature-detection mask:
    //   margin_mask  — excludes fixed bottom/top margins (subtitles area)
    //   feature_mask — VideoPreprocessor mask for logos/static overlays
    // The intersection (AND) of both is used. Neither zeroes display pixels.
    cv::Mat margin_mask = EdgeProcessor::buildMarginMask(
        video_width, video_height,
        /*top_frac=*/0.0f, /*bottom_frac=*/0.18f,
        /*left_frac=*/0.0f, /*right_frac=*/0.0f);

    cv::Mat combined_mask;
    if (!feature_mask.empty()) {
        cv::Mat fm_resized;
        cv::resize(feature_mask, fm_resized, cv::Size(video_width, video_height),
                   0, 0, cv::INTER_NEAREST);
        cv::bitwise_and(margin_mask, fm_resized, combined_mask);
    } else {
        combined_mask = margin_mask;
    }

    cv::Mat hud_mask;
    if (use_optical_flow) {
        std::cout << "   Algorithm: Optical Flow (LK) + Kalman Filter" << std::endl;
        hud_mask = combined_mask;
    }

    // For ORB/SIFT/Hybrid: the drone-frame crop geometry (GSD-normalized to
    // match the reference crops -- see the main loop below) is fixed for the
    // whole run, since video_frame_gsd comes from a single altitude estimate.
    // Compute it once here and reuse it both for aligning the feature mask
    // (immediately below) and inside the main loop, instead of recomputing
    // per frame.
    cv::Rect legacy_crop_roi;
    int      legacy_crop_target_px = 0;
    if (!use_optical_flow) {
        // Must stay SQUARE: the reference crops are square (kReferenceCropMeters
        // x kReferenceCropMeters), and clamping width/height independently
        // against the frame's two different dimensions (1920x1080) produces a
        // non-square rectangle that then gets force-resized into a square
        // target below -- silently stretching every real-world shape and
        // corrupting the geometry ORB/SIFT rely on. Clamp both to the SAME
        // value (bounded by the smaller frame dimension) instead.
        int desired_px = static_cast<int>(std::round(reference_crop_meters / video_frame_gsd));
        int take = std::max(20, std::min(desired_px, std::min(video_width, video_height)));
        int sx = video_width  / 2 - take / 2 + x_offset;
        int sy = video_height / 2 - take / 2 + y_offset;
        legacy_crop_roi = cv::Rect(sx, sy, take, take) &
                          cv::Rect(0, 0, video_width, video_height);
        if (legacy_crop_roi.width > 0)
            legacy_crop_target_px = std::max(20, static_cast<int>(
                std::round(legacy_crop_roi.width * video_frame_gsd / mpp)));
    }

    // =========================================================================
    // ESTIMATOR SETUP
    // =========================================================================
    std::unique_ptr<IPositionEstimator> estimator;
    std::string algorithm_name;

    if (use_optical_flow) {
        // GSD of the raw video frame (metres/pixel), from the altitude/HFOV
        // estimate -- NOT mpp, which is the *map's* resolution and has no
        // relation to how many metres a pixel of frame-to-frame optical-flow
        // displacement represents. Using mpp here was silently baking in a
        // ~4x scale error (e.g. map mpp ~1.0 vs actual video GSD ~0.24 on
        // Sample 2) that the tracker's own EMA self-correction is deliberately
        // too slow (SCALE_EMA_SLOW=0.03) to meaningfully fix within a single
        // ~150-frame video. setGsd() exists on OpticalFlowTracker but was
        // never actually called anywhere -- this was the only place it needed
        // to be.
        double gsd_init = video_frame_gsd;

        auto* tracker = new OpticalFlowTracker(
            gsd_init, reference_map,
            center_lat, center_lng, center_x, center_y,
            mpp, meters_per_degree_lat, meters_per_degree_lng,
            hud_mask);
        estimator.reset(tracker);
        algorithm_name = "optical_flow";
    } else {
        estimator = createPositionEstimator(algorithm);
        algorithm_name = estimator->getName();
        if (reference_crop_meters != kReferenceCropMeters) algorithm_name += "_fp";  // footprint-matched crops

        std::cout << "   Algorithm: " << algorithm_name << " + Kalman Filter" << std::endl;
        std::cout << "   Reference crops: " << reference_crops.size() << std::endl;

        // Crop+resize the mask identically to how each drone frame is
        // cropped+resized below, so it stays spatially aligned with what's
        // actually passed to detectAndCompute(). A size-mismatched mask does
        // NOT throw in OpenCV -- it silently applies an arbitrary, misaligned
        // corner of the mask, which is worse than no mask at all.
        cv::Mat aligned_mask;
        if (legacy_crop_roi.width > 0 && legacy_crop_roi.height > 0) {
            cv::resize(combined_mask(legacy_crop_roi), aligned_mask,
                       cv::Size(legacy_crop_target_px, legacy_crop_target_px),
                       0, 0, cv::INTER_NEAREST);
        }
        estimator->setFeatureMask(aligned_mask);
        estimator->setGeoReference(mpp, meters_per_degree_lat, meters_per_degree_lng);
        estimator->setReferenceCropMeters(reference_crop_meters);

        // Candidate re-centring, ON by default since 2026-11-24 (passed its pre-registered test; INVESTIGATION_LOG
        // "av1 dusk"). Outputs carry an "_rc" suffix so earlier results are never overwritten.
        //   DRONENAV_NO_RECENTRE=1      -> off (the previous default, byte-identical).
        //   DRONENAV_RECENTRE=<passes>  -> explicit request: refuse loudly if the estimator can't do it.
        //   neither                     -> 1 pass where supported (split_* with XFeat/ORB matching, no refiner);
        //                                  other estimators (orb, sift, DISK, refiner configs) run unchanged.
        const char* rc_env = std::getenv("DRONENAV_RECENTRE");
        if (std::getenv("DRONENAV_NO_RECENTRE") != nullptr) {
            if (rc_env) throw std::runtime_error("DRONENAV_RECENTRE and DRONENAV_NO_RECENTRE are both set");
            std::cout << "   Candidate re-centring: OFF (DRONENAV_NO_RECENTRE)" << std::endl;
        } else {
            const int passes = rc_env ? std::atoi(rc_env) : 1;
            const bool enabled = passes >= 1 && estimator->enableCandidateRecentring(
                reference_map, center_lat, center_lng, center_x, center_y, passes);
            if (rc_env && !enabled)
                throw std::runtime_error("DRONENAV_RECENTRE=" + std::string(rc_env) + ": candidate re-centring is not "
                                         "supported by '" + algorithm_name + "' (needs a split_* estimator whose "
                                         "matcher has an uncached-reference path, e.g. XFeat or ORB, and no refiner)");
            if (enabled) {
                algorithm_name += "_rc";
                std::cout << "   Candidate re-centring: ON (" << passes << " pass" << (passes > 1 ? "es" : "")
                          << "), output name " << algorithm_name << std::endl;
            } else {
                std::cout << "   Candidate re-centring: not supported by " << algorithm_name << " (off)" << std::endl;
            }
        }

        estimator->precompute(reference_crops);
    }

    // =========================================================================
    // KALMAN FILTER SETUP
    //
    // For optical flow the measurements are smooth incremental updates →
    // use lower process and measurement noise.  For ORB/SIFT the discrete
    // map-match jumps need higher measurement noise tolerance.
    // =========================================================================
    const double process_noise     = use_optical_flow ? 0.1  : 1.0;
    const double measurement_noise = use_optical_flow ? 5.0  : 20.0;

    DroneKalmanFilter kalman_filter(process_noise, measurement_noise,
                                     meters_per_degree_lat, meters_per_degree_lng);
    // Alternative to kalman_filter -- multi-hypothesis tracking, see
    // ParticleFilter.hpp and CLAUDE.md Investigation Log. Selected via
    // use_particle_filter; DroneKalmanFilter is untouched and remains the
    // default so the existing baseline stays available for comparison.
    ParticleFilter particle_filter(300);
    bool kalman_initialized = false;

    if (initial_position.first != 0.0 && initial_position.second != 0.0) {
        if (use_particle_filter)
            particle_filter.initialize(initial_position.first, initial_position.second, 0.0, 0.0);
        else
            kalman_filter.initialize(initial_position.first, initial_position.second, 0.0, 0.0);
        kalman_initialized = true;
        std::cout << "   Initial position: ("
                  << initial_position.first << ", " << initial_position.second << ")" << std::endl;
    } else {
        std::cout << "   ⚠️  No initial position — will use first visual estimate." << std::endl;
    }

    // =========================================================================
    // LIVE FILTER SELECTION (2026-11-26, INVESTIGATION_LOG "Causal Fusion Comparison")
    //
    // KF-VO (VoKalmanFilter: VO-driven position filter with a chi-square gate and consensus recovery) replaced the
    // constant-velocity DroneKalmanFilter as the live filter wherever a VO source exists. Outputs carry "_kfvo".
    // VO source (2026-11-29, INVESTIGATION_LOG "Stills VO C++ Port"):
    //   live   -- the C++ stills VO (LiveStillsVo) from the original stills + AGL/attitude/compass, causally; outputs
    //             add "_lvo". Default whenever Main supplies live_vo (dataset samples with the calibration files).
    //   replay -- CSV Files/vo_replay_<sample>.csv (scripts/causal_fusion_compare.py --export-replay), as 2026-11-26.
    // DRONENAV_VO=live|replay forces one (error if unavailable). DRONENAV_LIVE_FILTER=kalman forces the old filter
    // (byte-identical to before); =kfvo requires a VO source. Haifa / sims / optical flow keep DroneKalmanFilter.
    // =========================================================================
    std::unique_ptr<VoKalmanFilter> kfvo;
    std::unique_ptr<LiveStillsVo> live_vo_run;
    VoReplay vo_replay;
    double kfvo_lat0 = 0.0, kfvo_lng0 = 0.0, kfvo_mlng = 0.0;
    const double kfvo_mlat = 111320.0;
    bool kfvo_started = false;
    {
        const char* lf = std::getenv("DRONENAV_LIVE_FILTER");
        const std::string mode = lf ? lf : "";
        if (!mode.empty() && mode != "kalman" && mode != "kfvo")
            throw std::runtime_error("DRONENAV_LIVE_FILTER must be 'kalman' or 'kfvo', got '" + mode + "'");
        const char* vs = std::getenv("DRONENAV_VO");
        const std::string vo_mode = vs ? vs : "";
        if (!vo_mode.empty() && vo_mode != "live" && vo_mode != "replay")
            throw std::runtime_error("DRONENAV_VO must be 'live' or 'replay', got '" + vo_mode + "'");
        const std::string replay_path = "CSV Files/vo_replay_" + video_name + ".csv";
        const bool have_replay = std::ifstream(replay_path).good();
        if (vo_mode == "live" && !live_vo)
            throw std::runtime_error("DRONENAV_VO=live but no live VO source for " + video_name);
        if (vo_mode == "replay" && !have_replay)
            throw std::runtime_error("DRONENAV_VO=replay but " + replay_path + " does not exist");
        const bool filter_ok = mode != "kalman" && !use_optical_flow && !use_particle_filter;
        const bool use_live = filter_ok && live_vo != nullptr && vo_mode != "replay";
        const bool use_replay = filter_ok && !use_live && have_replay;
        if (mode == "kfvo" && !use_live && !use_replay)
            throw std::runtime_error("DRONENAV_LIVE_FILTER=kfvo but no VO source (live or " + replay_path + ")");
        if (use_live || use_replay) {
            if (use_live) {
                live_vo_run = std::make_unique<LiveStillsVo>(*live_vo);
                kfvo = std::make_unique<VoKalmanFilter>(live_vo->params);
            } else {
                vo_replay = VoReplay::load(replay_path);
                kfvo = std::make_unique<VoKalmanFilter>(vo_replay.params);
            }
            if (initial_position.first != 0.0 && initial_position.second != 0.0) {
                kfvo_lat0 = initial_position.first;
                kfvo_lng0 = initial_position.second;
                kfvo_mlng = 111320.0 * std::cos(kfvo_lat0 * M_PI / 180.0);
                kfvo->initialize(0.0, 0.0);
            }
            algorithm_name += use_live ? "_kfvo_lvo" : "_kfvo";
            if (use_live && live_vo->params.deviationOn()) algorithm_name += "_dev";   // compass deviation (v3)
            if (use_live)
                std::cout << "   Live filter: KF-VO with LIVE stills VO (pair log " << live_vo->pair_log_csv
                          << "), output name " << algorithm_name << std::endl;
            else
                std::cout << "   Live filter: KF-VO (VO replay " << replay_path << ", " << vo_replay.steps.size()
                          << " steps), output name " << algorithm_name << std::endl;
        } else {
            std::cout << "   Live filter: constant-velocity Kalman"
                      << (mode == "kalman" ? " (DRONENAV_LIVE_FILTER=kalman)" : " (no VO source)") << std::endl;
        }
    }

    // =========================================================================
    // OUTPUT SETUP
    // =========================================================================
    // WINDOW_NORMAL: user-resizable (drag the edges / maximise); KEEPRATIO letterboxes instead of stretching.
    cv::namedWindow("Video Navigation", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::namedWindow("Video Frame",      cv::WINDOW_NORMAL);
    const NavigationView nav_view(
        reference_map,
        [&](double lat, double lng) {
            return CoordinateUtils::latLngToPixel(lat, lng, center_lat, center_lng, center_x, center_y, mpp,
                                                  meters_per_degree_lat, meters_per_degree_lng);
        },
        ground_truth_path, mpp);
    {   // open the window at the view's own aspect ratio (sidebar + panels), at most 1800 x 900
        const cv::Mat probe = nav_view.render({}, {}, {}, initial_position);
        const double cols = probe.cols + navSidebarWidth(probe);
        const double k = std::min(1800.0 / cols, 900.0 / probe.rows);
        cv::resizeWindow("Video Navigation", static_cast<int>(cols * k), static_cast<int>(probe.rows * k));
    }

    mkdir("Videos",    0755);
    mkdir("CSV Files", 0755);

    std::string output_video_path = "Videos/navigation_" + algorithm_name +
                                    "_" + location_name + "_" + video_name + ".avi";
    // Navigation video is opt-in (DRONENAV_SAVE_VIDEO=1): 0.04-0.5 GB per run,
    // and run videos aren't kept until results are good. The CSV is the record.
    cv::VideoWriter video_writer;
    // Frame size keeps the display's aspect ratio (sidebar + NavigationView panels), 1800 px wide.
    cv::Size video_size(1200, 800);
    {
        const cv::Mat probe = nav_view.render({}, {}, {}, initial_position);
        const int cols = probe.cols + navSidebarWidth(probe);
        video_size = cv::Size(1800, std::max(2, static_cast<int>(std::lround(1800.0 * probe.rows / cols)) & ~1));
    }
    if (std::getenv("DRONENAV_SAVE_VIDEO") != nullptr) {
        video_writer.open(output_video_path,
                          cv::VideoWriter::fourcc('M','J','P','G'),
                          fps / frame_skip,
                          video_size, true);
    } else {
        std::cout << "   Navigation video not saved (set DRONENAV_SAVE_VIDEO=1 to save it)." << std::endl;
    }

    std::string telemetry_path = "CSV Files/video_telemetry_" + algorithm_name +
                                 "_" + location_name + "_" + video_name + ".csv";
    std::ofstream telemetry_file(telemetry_path);
    if (!telemetry_file.is_open()) {
        std::cerr << "❌ Could not create telemetry file." << std::endl;
        return;
    }
    telemetry_file << "Frame,Time_Sec,Raw_Lat,Raw_Lng,Predicted_Lat,Predicted_Lng,"
                   << "Filtered_Lat,Filtered_Lng,Match_Confidence,Innovation_M,"
                   << "Outlier_Rejected,Best_Match_Idx,Algorithm,"
                   << "Inliers,Measurement_Valid,Correct_Candidate_Rank,"
                   << "Top1_Min_Dist_M,Top5_Min_Dist_M,Top10_Min_Dist_M,"
                   << "RunnerUp_Inliers,RunnerUp_Dist_M,H_Scale,H_Rot_Deg,H_Aniso,"
                   << "Sqrt_P_M,Sqrt_Pc_M,Track_State,R95_M\n";

    // =========================================================================
    // TRAJECTORY STORAGE
    // =========================================================================
    std::vector<std::pair<double, double>> raw_positions;
    std::vector<std::pair<double, double>> filtered_positions;
    std::vector<std::pair<double, double>> predicted_positions;
    cv::Mat last_display;   // final navigation view, for DRONENAV_SAVE_SNAPSHOT
    std::vector<double> confidences;
    std::vector<double> innovations_history;
    // Ground-truth path built up progressively as frames process, same
    // {0,0}-sentinel-for-gaps convention as raw_positions above -- lets the
    // actual-vs-estimated overlay below draw only through frames seen so far.
    std::vector<std::pair<double, double>> gt_positions_drawn;

    int outliers_rejected    = 0;
    int low_confidence_count = 0;

    // Lower rejection threshold for optical flow (flow updates are much smoother
    // than discrete map matches, so consecutive rejections mean genuine problems)
    const int MAX_CONSECUTIVE_REJECTIONS = use_optical_flow ? 5 : 10;
    int consecutive_rejections = 0;

    // A recoverable narrow-search-window prior (bias search toward the
    // Kalman filter's own predicted position, with both a stuck-rejection
    // escape hatch and a periodic unconditional full-database re-check) was
    // tried and reverted here -- measured worse than always searching the
    // full database on flight 01 (raw/filtered mean ~3020m vs baseline's
    // 2463m/2269m), even after the periodic re-check fix. Root cause: a
    // narrow window can make wrong matches look self-consistent (low
    // innovation, high confidence) without ever triggering the rejection-
    // based escape hatch, and even the periodic full-database correction
    // gets rejected by the same innovation-gate that's supposed to reject
    // noise, since it rarely individually clears the >=0.7 confidence bar
    // needed to override an already-confident (if wrong) filter belief. See
    // CLAUDE.md Investigation Log -- this is evidence single-hypothesis
    // tracking with outlier rejection is structurally limited here,
    // regardless of search-window management, and multi-hypothesis (particle
    // filter) tracking is the more principled next step if revisited.

    // =========================================================================
    // MAIN PROCESSING LOOP
    // =========================================================================
    std::cout << "\n🚁 Processing frames..." << std::endl;

    cv::Mat frame;
    int frame_idx        = 0;
    int processed_frames = 0;

    // Only used when frame_times_sec is supplied (see dt computation below).
    double last_real_time_sec = 0.0;
    bool   have_last_real_time = false;

    // Profiling (DRONENAV_PROFILE, see StageProfiler.hpp): optional frame cap for short runs.
    if (StageProfiler::enabled()) {
        if (const char* mf = std::getenv("DRONENAV_MAX_FRAMES")) max_frames_to_process = std::atoi(mf);
    }
    auto t_frame0 = std::chrono::steady_clock::now();
    while (true) {
        bool got_frame;
        { StageProfiler::ScopedStage s("1 video decode (incl. skipped)"); got_frame = video.read(frame); }
        if (!got_frame) break;

        if (frame_idx < start_frame_idx)      { ++frame_idx; continue; }
        if (frame_idx % frame_skip != 0)      { ++frame_idx; continue; }

        if (max_frames_to_process > 0 && processed_frames >= max_frames_to_process) {
            std::cout << "Reached max_frames_to_process (" << max_frames_to_process << "), stopping." << std::endl;
            break;
        }
        double time_sec, dt;
        if (frame_times_sec && frame_idx < static_cast<int>(frame_times_sec->size())) {
            time_sec = (*frame_times_sec)[frame_idx];
            dt = have_last_real_time ? (time_sec - last_real_time_sec) : (frame_skip / fps);
            last_real_time_sec = time_sec;
            have_last_real_time = true;
        } else {
            time_sec = frame_idx / fps;
            dt       = frame_skip / fps;
        }

        t_frame0 = std::chrono::steady_clock::now();
        // --- Pre-process frame ---
        auto t_pre0 = std::chrono::steady_clock::now();
        cv::Mat processed_frame;

        if (use_optical_flow) {
            // For optical flow: CLAHE + HUD mask (no ROI crop — we want full frame
            // so the tracker has the widest possible area to find features in)
            processed_frame = EdgeProcessor::preprocessFrame(frame, hud_mask);
        } else {
            // GSD-normalized crop for ORB/SIFT/Hybrid, using the geometry
            // computed once above (legacy_crop_roi/legacy_crop_target_px) so
            // it stays in lockstep with the feature mask's alignment. Resizing
            // to a footprint-matched pixel size (rather than a fixed size)
            // keeps this crop's real-world scale equal to the reference
            // crops' scale (mpp) -- without it, ORB/SIFT would be matching
            // images representing two different real-world footprints.
            if (legacy_crop_roi.width > 0 && legacy_crop_roi.height > 0) {
                // Telemetry-as-prior pre-warp (STRATEGY.md Phase 2): if a
                // per-frame heading is available, rotate the crop to
                // north-up BEFORE handing it to the estimator, so matching
                // only needs to find a near-identity rotation instead of an
                // arbitrary one. The original "+heading verified" sign was
                // wrong (see the 2026-11-18 note below).
                bool have_heading = frame_headings_deg &&
                    frame_idx < static_cast<int>(frame_headings_deg->size()) &&
                    std::isfinite((*frame_headings_deg)[frame_idx]);

                bool rotated = false;
                if (have_heading) {
                    // Rewritten 2026-11-18. (1) SIGN: north-up needs -heading
                    // (UAV-VisLoc Phi1): angle sweep on flight 01 still 320 gave
                    // 48 inliers at -Phi1 vs 7 at +Phi1, so the old +heading
                    // rotated frames AWAY from north-up. (2) GEOMETRY: the old
                    // version rotated a 1.41x padded square that must fit inside
                    // the frame; at UAV-VisLoc GSDs the crop is already ~frame
                    // height, so the padding was clamped and corners went black
                    // anyway. Warping the FULL frame about the crop centre
                    // straight into a take x take output uses every real pixel
                    // the frame has; only the part of the north-up square the
                    // camera never saw is black.
                    // Measured motivation: on the fixed-cache runs (01/03/04/08)
                    // frames within 20 deg of north-up land within 200 m 83% of
                    // the time, frames rotated >= 70 deg only 7-15%.
                    const int take = legacy_crop_roi.width;
                    const double heading_deg = (*frame_headings_deg)[frame_idx];
                    const cv::Point2f c(legacy_crop_roi.x + take / 2.0f, legacy_crop_roi.y + take / 2.0f);
                    cv::Mat rotated_crop = headingPrewarpCrop(frame, c, take, heading_deg);
                    cv::resize(rotated_crop, processed_frame,
                               cv::Size(legacy_crop_target_px, legacy_crop_target_px));
                    rotated = true;
                    if (StageProfiler::enabled()) StageProfiler::add("p heading pre-warp applied", 0.0);
                }
                if (!rotated) {
                    cv::resize(frame(legacy_crop_roi), processed_frame,
                               cv::Size(legacy_crop_target_px, legacy_crop_target_px));
                }
            } else {
                processed_frame = frame.clone();
            }
        }

        // =====================================================================
        // KALMAN PREDICTION
        // =====================================================================
        std::pair<double, double> predicted_position = {0.0, 0.0};
        if (kalman_initialized) {
            predicted_position = use_particle_filter ? particle_filter.predict(dt)
                                                      : kalman_filter.predict(dt);
            predicted_positions.push_back(predicted_position);
        }

        // =====================================================================
        // VISUAL ESTIMATION
        // =====================================================================
        std::pair<double, double> last_position =
            filtered_positions.empty() ? initial_position : filtered_positions.back();
        if (last_position.first == 0.0 && last_position.second == 0.0)
            last_position = {center_lat, center_lng};

        // Heading-consistency match scoring (Phase A1) was tried and
        // reverted here -- measured worse on flight 01 (filtered mean error
        // 2269m -> 2407m). See ORBFeatureEstimator.cpp and CLAUDE.md
        // Investigation Log for the diagnosis (RANSAC-implied rotation is
        // too noisy on the weak, low-inlier matches that make up most
        // frames to be a useful tiebreaker).

        if (StageProfiler::enabled()) StageProfiler::add("2 preprocess + crop", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count());
        auto t_est0 = std::chrono::steady_clock::now();
        PositionEstimate estimate;
        if (use_optical_flow) {
            // Pass the full preprocessed frame — OpticalFlowTracker handles its own
            // internal state (prev_gray, tracked_points, etc.)
            estimate = estimator->estimatePosition(
                processed_frame, reference_crops, last_position);
        } else {
            // Legacy path: full-database crop matching.
            //
            // Previously restricted to crops within 400m of the Kalman
            // filter's own predicted position. That's a feedback trap: once
            // the prediction drifts even slightly, the next search excludes
            // the true position's crops entirely, so the raw match can only
            // ever confirm the wrong neighborhood -- there is no way back.
            // A recoverable narrow-window variant was also tried (see the
            // comment above MAX_CONSECUTIVE_REJECTIONS) and measured worse,
            // not better. The threaded Stage-1 matcher (ThreadPool/
            // SyncBarrier in ORB/SIFTFeatureEstimator) was already built to
            // handle the full crop database in parallel, so there's no need
            // for a restriction to keep per-frame latency bounded.
            estimate = estimator->estimatePosition(
                processed_frame, reference_crops, last_position);
        }

        if (StageProfiler::enabled()) StageProfiler::add("3 estimatePosition (total)", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_est0).count());
        auto t_rest0 = std::chrono::steady_clock::now();
        std::pair<double, double> raw_position  = estimate.position;
        double                    confidence     = estimate.confidence;
        int                       best_match_idx = estimate.best_match_idx;

        raw_positions.push_back(raw_position);
        confidences.push_back(confidence);
        bool has_gt_this_frame =
            ground_truth_path && frame_idx < static_cast<int>(ground_truth_path->size()) &&
            (*ground_truth_path)[frame_idx].first != 0.0;
        gt_positions_drawn.push_back(
            has_gt_this_frame ? (*ground_truth_path)[frame_idx] : std::pair<double, double>{0.0, 0.0});

        // =====================================================================
        // recall@k INSTRUMENTATION (STRATEGY.md Sec 7) -- separates "was the
        // right crop even retrieved" from "did the fusion layer trust it."
        // Computed here (not inside the estimator) because ground truth is
        // only available at this layer. 1-indexed rank of the first
        // RANSAC-surviving candidate within kReferenceCropMeters/2 of the
        // true position (inside that candidate crop's own real-world
        // footprint) among estimate.candidates sorted by score (inlier
        // count) descending; -1 if none qualify; -2 (no ground truth this
        // frame) written as blank in the CSV. recall@k for any k is then
        // just 0 < rank <= k -- more informative than baking in fixed
        // recall@{1,5,10} boolean columns.
        //
        // PDM@K (STRATEGY.md Sec 7's PDM@K -- an honestly-scoped INTERPRETATION
        // of AnyVisLoc's stated purpose, not a verified reproduction of their
        // exact published formula; see CLAUDE.md): recall@k is binary (was the
        // correct crop literally in the top-k) and throws away how close a
        // near-miss was. For K in {1,5,10}, track the minimum ground-truth
        // distance among the top-K candidates by score -- "if a perfect
        // downstream selector always picked the best of the top-K, what's the
        // position error." -1.0 sentinel (blank CSV cell) when not computable
        // this frame. Reuses the same score-sorted candidate list the rank
        // computation above already builds -- no extra sort needed.
        // =====================================================================
        int correct_candidate_rank = -2;  // sentinel: no ground truth this frame
        double top1_min_dist = -1.0, top5_min_dist = -1.0, top10_min_dist = -1.0;
        if (has_gt_this_frame && !estimate.candidates.empty()) {
            auto sorted_candidates = estimate.candidates;
            std::sort(sorted_candidates.begin(), sorted_candidates.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });

            const std::pair<double, double>& true_pos = (*ground_truth_path)[frame_idx];
            correct_candidate_rank = -1;  // no qualifying candidate found
            double running_min_dist = std::numeric_limits<double>::max();
            for (size_t i = 0; i < sorted_candidates.size(); ++i) {
                double dist = CoordinateUtils::calculateDistance(
                    sorted_candidates[i].first, true_pos,
                    meters_per_degree_lat, meters_per_degree_lng);
                if (dist <= kReferenceCropMeters / 2.0 && correct_candidate_rank == -1) {
                    correct_candidate_rank = static_cast<int>(i) + 1;
                }
                running_min_dist = std::min(running_min_dist, dist);
                bool is_last = (i + 1 == sorted_candidates.size());
                if (i == 0)                top1_min_dist  = running_min_dist;
                if (i == 4 || is_last)      top5_min_dist  = running_min_dist;
                if (i == 9 || is_last)      top10_min_dist = running_min_dist;
            }
        } else if (has_gt_this_frame) {
            correct_candidate_rank = -1;  // had ground truth, but no surviving candidates at all
        }

        // =====================================================================
        // KALMAN UPDATE with recovery mechanism
        // =====================================================================
        std::pair<double, double> filtered_position;
        double innovation      = 0.0;
        bool   outlier_rejected = false;
        VoKalmanFilter::Result kf_flag;   // clear-evidence flag (KF-VO only; flag_on false otherwise -> blank columns)

        if (kfvo) {
            // KF-VO: odometry step (replayed, past only) then the gated anchor update -- see VoKalmanFilter.hpp.
            if (!kfvo->initialized()) {   // no initial position: anchor the local frame at the first raw estimate
                kfvo_lat0 = raw_position.first;
                kfvo_lng0 = raw_position.second;
                kfvo_mlng = 111320.0 * std::cos(kfvo_lat0 * M_PI / 180.0);
                kfvo->initialize(0.0, 0.0);
            }
            VoStep live_step;
            const VoStep* step = nullptr;
            if (live_vo_run) {
                // Always advance the live VO (it needs every still's features), even on the first processed frame.
                if (live_vo_run->step(frame_idx, live_step) && kfvo_started) step = &live_step;
            } else {
                const auto it = vo_replay.steps.find(frame_idx);
                if (kfvo_started && it != vo_replay.steps.end()) step = &it->second;
            }
            kfvo_started = true;
            const VoKalmanFilter::Result r = kfvo->advance(
                step, estimate.measurement_valid,
                (raw_position.second - kfvo_lng0) * kfvo_mlng, (raw_position.first - kfvo_lat0) * kfvo_mlat,
                estimate.inliers, estimate.runner_up_inliers);
            kf_flag = r;
            auto to_ll = [&](double e, double n) {
                return std::pair<double, double>{kfvo_lat0 + n / kfvo_mlat, kfvo_lng0 + e / kfvo_mlng};
            };
            predicted_position = to_ll(r.pred_e, r.pred_n);
            if (!predicted_positions.empty()) predicted_positions.back() = predicted_position;
            filtered_position = to_ll(r.e, r.n);
            innovation = r.innovation_m;
            outlier_rejected = r.rejected;
            if (r.rejected) ++outliers_rejected;
            if (r.reset) std::cout << "   KF-VO: reset to the causal consensus at frame " << frame_idx << std::endl;
            innovations_history.push_back(innovation);

        } else if (use_particle_filter) {
            if (!kalman_initialized) {
                particle_filter.initialize(raw_position.first, raw_position.second, 0.0, 0.0);
                kalman_initialized = true;
                filtered_position  = raw_position;
                std::cout << "   ✓ Particle filter initialized at frame " << frame_idx << std::endl;
            } else {
                // The particle filter's update step uses the entire list of
                // candidates from the estimator: each particle is reweighted by
                // its Gaussian likelihood to the NEAREST candidate position.
                // NOTE (corrected 2026-11-29): candidate scores (inlier counts)
                // are IGNORED -- ParticleFilter::update never reads cand.second,
                // so a 5-inlier decoy pulls as hard as a 200-inlier match. The
                // positions are also grid-crop centres, not homography
                // positions, and there is no odometry. This path is hard-coded
                // off and is not a fair competitor as written; the evaluated
                // particle filter is PF-VO in scripts/causal_fusion_compare.py.
                filtered_position = particle_filter.update(estimate.candidates, confidence);
            }
            // Innovation and outlier rejection are concepts for a single-hypothesis
            // filter (like Kalman). They don't apply here, so we leave them at 0.
            innovations_history.push_back(innovation);

        } else if (!kalman_initialized) {
            kalman_filter.initialize(raw_position.first, raw_position.second, 0.0, 0.0);
            kalman_initialized = true;
            filtered_position  = raw_position;
            std::cout << "   ✓ Kalman initialized at frame " << frame_idx << std::endl;
            innovations_history.push_back(0.0);

        } else if (!estimate.measurement_valid) {
            // No candidate produced a geometrically consistent homography --
            // there is no real measurement this frame (STRATEGY.md Sec 4.3
            // #2: previously this case was indistinguishable from a genuine
            // low-confidence measurement and still got fused via
            // kalman_filter.update(), letting a known-bad guess move the
            // state). Skip the measurement update entirely and coast on the
            // prediction -- this is NOT the same as an innovation-gated
            // outlier rejection (that still trusted the raw position enough
            // to compute an innovation against it), so it's counted and
            // logged separately (Measurement_Valid CSV column).
            filtered_position = predicted_position;
            innovations_history.push_back(0.0);

        } else {
            innovation = kalman_filter.getInnovation(raw_position.first, raw_position.second);

            // For optical flow the displacement per frame is small and smooth:
            // tighten the innovation threshold to catch genuine jumps early.
            double innovation_threshold;
            if (use_optical_flow) {
                // Scale with confidence but keep tighter bounds
                innovation_threshold = (confidence > 0.7) ? 80.0 :
                                       (confidence > 0.5) ? 40.0 : 25.0;
            } else {
                innovation_threshold = (confidence > 0.7) ? 150.0 :
                                       (confidence > 0.5) ?  80.0 : 50.0;
            }

            filtered_position = kalman_filter.update(
                raw_position.first, raw_position.second,
                confidence, innovation_threshold);

            if (innovation > innovation_threshold && confidence < 0.7) {
                outlier_rejected = true;
                ++outliers_rejected;
                ++consecutive_rejections;
                innovations_history.push_back(innovation_threshold);

                if (consecutive_rejections >= MAX_CONSECUTIVE_REJECTIONS) {
                    std::cout << "   ⚠️  Filter stuck (" << consecutive_rejections
                              << " consecutive rejections). Resetting to raw estimate." << std::endl;
                    kalman_filter.initialize(
                        raw_position.first, raw_position.second, 0.0, 0.0);
                    filtered_position     = raw_position;
                    consecutive_rejections = 0;
                }
            } else {
                consecutive_rejections = 0;
                innovations_history.push_back(innovation);
            }
        }

        filtered_positions.push_back(filtered_position);
        if (confidence < 0.5) ++low_confidence_count;

        // =====================================================================
        // TELEMETRY
        // =====================================================================
        auto fmt_dist_or_blank = [](double d) -> std::string {
            if (d < 0) return "";
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << d;
            return oss.str();
        };
        telemetry_file
            << frame_idx << ","
            << std::fixed << std::setprecision(2) << time_sec << ","
            << std::setprecision(8)
            << raw_position.first      << "," << raw_position.second      << ","
            << predicted_position.first << "," << predicted_position.second << ","
            << filtered_position.first  << "," << filtered_position.second  << ","
            << std::setprecision(4) << confidence << ","
            << std::setprecision(2) << innovation << ","
            << (outlier_rejected ? "1" : "0") << ","
            << best_match_idx << ","
            << algorithm_name << ","
            << estimate.inliers << ","
            << (estimate.measurement_valid ? "1" : "0") << ","
            << (correct_candidate_rank == -2 ? "" : std::to_string(correct_candidate_rank)) << ","
            << fmt_dist_or_blank(top1_min_dist)  << ","
            << fmt_dist_or_blank(top5_min_dist)  << ","
            << fmt_dist_or_blank(top10_min_dist) << ","
            // Anchor-side evidence (2026-11-29; blank when the estimator does not compute it)
            << estimate.runner_up_inliers << ","
            << (estimate.runner_up_dist_m < 0 ? std::string() : std::to_string(estimate.runner_up_dist_m)) << ","
            << (estimate.h_scale > 0 ? std::to_string(estimate.h_scale) : std::string()) << ","
            << (estimate.h_scale > 0 ? std::to_string(estimate.h_rot_deg) : std::string()) << ","
            << (estimate.h_scale > 0 ? std::to_string(estimate.h_aniso) : std::string()) << ","
            // Clear-evidence flag (2026-12-17; blank unless KF-VO with the compass deviation off). R95_M only when TRACKING.
            << std::setprecision(4);
        if (kf_flag.flag_on)
            telemetry_file << kf_flag.sqrt_p << "," << kf_flag.sqrt_pc << ","
                           << (kf_flag.uncertain ? "UNCERTAIN" : "TRACKING") << ",";
        else
            telemetry_file << ",,,";
        if (kf_flag.flag_on && !kf_flag.uncertain) telemetry_file << kf_flag.r95;
        telemetry_file << "\n";
        // Flushed every frame (not just at loop exit) so a run that's killed
        // partway through -- e.g. for a quick "run ~1 min, inspect partial
        // results" iteration check -- doesn't lose buffered-but-unwritten
        // rows. Negligible cost next to per-frame ORB/SIFT matching time.
        telemetry_file.flush();

        // =====================================================================
        // VISUALIZATION
        // =====================================================================
        // Three synchronised panels [truth | estimate | overlay + error whiskers] on a dimmed crop of the map
        // (NavigationView.hpp). Frame / confidence / outlier status live in the sidebar below.
        cv::Mat display_map = nav_view.render(gt_positions_drawn, raw_positions, filtered_positions, initial_position);

        // Progress sidebar to the LEFT of the map -- the "Frame: X/total" text
        // overlaid on the map itself is unreadably small once a multi-thousand-
        // pixel reference map is scaled down to fit a WINDOW_NORMAL window on a
        // long flight. This panel's text is sized relative to its own width, so
        // it stays legible no matter how far the window is scaled.
        {
            int side_w = navSidebarWidth(display_map);
            cv::Mat sidebar(display_map.rows, side_w, display_map.type(),
                            cv::Scalar(38, 38, 38));
            double s = side_w / 340.0;              // base font scale
            int    m = static_cast<int>(24 * s);   // left margin
            int    y = static_cast<int>(70 * s);
            auto put = [&](const std::string& t, double sc, cv::Scalar col,
                           int thick, int dy) {
                cv::putText(sidebar, t, cv::Point(m, y), cv::FONT_HERSHEY_SIMPLEX,
                            sc, col, thick, cv::LINE_AA);
                y += dy;
            };
            put("FRAME", 0.9 * s, cv::Scalar(170, 170, 170), 2, int(70 * s));
            put(std::to_string(frame_idx) + " / " + std::to_string(total_frames),
                1.7 * s, cv::Scalar(255, 255, 255), 3, int(70 * s));
            double pct = total_frames > 0 ? (100.0 * frame_idx / total_frames) : 0.0;
            {
                std::ostringstream p; p << std::fixed << std::setprecision(1) << pct << " %";
                put(p.str(), 1.2 * s, cv::Scalar(0, 220, 255), 2, int(50 * s));
            }
            // progress bar
            int bx = m, bw = side_w - 2 * m, bh = int(26 * s);
            cv::rectangle(sidebar, cv::Rect(bx, y, bw, bh), cv::Scalar(90, 90, 90), 1);
            cv::rectangle(sidebar, cv::Rect(bx, y, int(bw * pct / 100.0), bh),
                          cv::Scalar(0, 200, 120), cv::FILLED);
            y += int(70 * s);
            {
                std::ostringstream tt; tt << "t = " << std::fixed << std::setprecision(1)
                                          << time_sec << " s";
                put(tt.str(), 0.8 * s, cv::Scalar(220, 220, 220), 2, int(45 * s));
            }
            {
                cv::Scalar cc = (confidence > 0.7) ? cv::Scalar(0, 255, 0)
                              : (confidence > 0.5) ? cv::Scalar(0, 255, 255)
                                                   : cv::Scalar(0, 0, 255);
                std::ostringstream cf; cf << "conf = " << std::fixed << std::setprecision(2)
                                          << confidence;
                put(cf.str(), 0.8 * s, cc, 2, int(45 * s));
            }
            {
                double opct = processed_frames > 0
                    ? 100.0 * outliers_rejected / processed_frames : 0.0;
                std::ostringstream oo; oo << "outliers " << std::fixed
                                          << std::setprecision(0) << opct << "%";
                put(oo.str(), 0.8 * s, cv::Scalar(200, 200, 200), 2, int(45 * s));
            }
            if (kf_flag.flag_on) {   // clear-evidence flag badge: lime TRACKING (+ r95) / coral UNCERTAIN
                const bool u = kf_flag.uncertain;
                const int bh2 = int(56 * s);
                cv::rectangle(sidebar, cv::Rect(m, y - int(40 * s), side_w - 2 * m, bh2),
                              u ? cv::Scalar(89, 111, 255) : cv::Scalar(200, 245, 230), cv::FILLED);
                std::ostringstream b;
                b << (u ? "UNCERTAIN" : "TRACKING");
                if (!u) b << "  r95 " << std::fixed << std::setprecision(0) << kf_flag.r95 << " m";
                cv::putText(sidebar, b.str(), cv::Point(m + int(10 * s), y), cv::FONT_HERSHEY_SIMPLEX, 0.75 * s,
                            u ? cv::Scalar(5, 11, 42) : cv::Scalar(60, 70, 0), 2, cv::LINE_AA);
                y += bh2;
                std::ostringstream q;
                q << "sqrtP " << std::fixed << std::setprecision(0) << kf_flag.sqrt_p << "  sqrtPc "
                  << kf_flag.sqrt_pc << " m";
                put(q.str(), 0.65 * s, cv::Scalar(220, 220, 220), 2, int(45 * s));
            }
            if (outlier_rejected)
                put("OUTLIER REJECTED", 0.75 * s, cv::Scalar(0, 0, 255), 2, int(45 * s));
            if (consecutive_rejections > 3)
                put("FILTER DRIFTING (" + std::to_string(consecutive_rejections) + ")",
                    0.7 * s, cv::Scalar(0, 140, 255), 2, int(45 * s));
            if (use_optical_flow) {
                if (auto* tracker = dynamic_cast<OpticalFlowTracker*>(estimator.get()))
                    put("tracked pts " + std::to_string(tracker->trackedPointCount()), 0.7 * s,
                        cv::Scalar(200, 255, 200), 2, int(45 * s));
            }

            cv::hconcat(std::vector<cv::Mat>{sidebar, display_map}, display_map);
        }

        if (StageProfiler::enabled()) StageProfiler::add("4 kalman + recall + csv + drawing", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rest0).count());
        auto t_show0 = std::chrono::steady_clock::now();
        last_display = display_map;
        cv::imshow("Video Navigation", display_map);
        // Always show the original colour frame — processed_frame is internal only
        cv::imshow("Video Frame", frame);

        if (video_writer.isOpened()) {
            cv::Mat out;
            cv::resize(display_map, out, video_size, 0, 0, cv::INTER_AREA);
            video_writer.write(out);
        }

        if (processed_frames % 10 == 0)
            std::cout << "   Frame " << frame_idx << "/" << total_frames
                      << " (" << std::setprecision(1) << (frame_idx * 100.0 / total_frames)
                      << "%)  conf=" << std::setprecision(3) << confidence
                      << "  innov=" << std::setprecision(1) << innovation << "m"
                      << "  consec_reject=" << consecutive_rejections << std::endl;

        if (StageProfiler::enabled()) StageProfiler::add("5 imshow + video write + log", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_show0).count());
        int key;
        { StageProfiler::ScopedStage s("6 waitKey(1)"); key = cv::waitKey(1); }
        if (key == 'q' || key == 27) { std::cout << "Cancelled.\n"; break; }
        if (key == ' ')              { std::cout << "Paused.\n"; cv::waitKey(0); }

        if (StageProfiler::enabled()) StageProfiler::add("0 FRAME TOTAL (excl. decode)", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_frame0).count());
        ++frame_idx;
        ++processed_frames;
    }
    StageProfiler::report(processed_frames, "processVideoNavigation");

    // =========================================================================
    // CLEANUP & SUMMARY
    // =========================================================================
    video.release();
    if (video_writer.isOpened()) video_writer.release();
    telemetry_file.close();

    std::cout << "\n" << std::string(80,'=') << std::endl;
    std::cout << "✅ COMPLETE  |  " << processed_frames << " frames processed" << std::endl;

    double total_outlier_pct = processed_frames > 0
        ? 100.0 * outliers_rejected / processed_frames : 0.0;
    std::cout << "   Outliers rejected:    " << outliers_rejected
              << " (" << std::setprecision(1) << total_outlier_pct << "%)" << std::endl;
    std::cout << "   Low confidence (<0.5): " << low_confidence_count << std::endl;

    if (!confidences.empty()) {
        double avg = 0; for (double c : confidences) avg += c;
        std::cout << "   Avg confidence: " << std::setprecision(3)
                  << avg / confidences.size() << std::endl;
    }

    std::cout << "   Telemetry: " << telemetry_path << std::endl;

    if (!innovations_history.empty()) {
        cv::Mat graph = createErrorGraph(innovations_history,
                                         algorithm_name + " Kalman Innovation");
        cv::imshow("Tracking Stability", graph);
    }

    // End-of-run snapshot, opt-in (DRONENAV_SAVE_SNAPSHOT=1, 2026-11-26): the final navigation view, the innovation
    // graph shown above, and the filtered error vs ground truth -> Images/run_snapshots/<algorithm>_<video>_*.png.
    if (std::getenv("DRONENAV_SAVE_SNAPSHOT") != nullptr) {
        mkdir("Images", 0755);
        mkdir("Images/run_snapshots", 0755);
        const std::string base = "Images/run_snapshots/" + algorithm_name + "_" + video_name;
        if (!last_display.empty()) cv::imwrite(base + "_navigation.png", last_display);
        if (!innovations_history.empty())
            cv::imwrite(base + "_innovation.png",
                        createErrorGraph(innovations_history, algorithm_name + " Kalman Innovation"));
        std::vector<double> gt_err;
        for (size_t k = 0; k < filtered_positions.size() && k < gt_positions_drawn.size(); ++k)
            if (gt_positions_drawn[k].first != 0.0)
                gt_err.push_back(CoordinateUtils::calculateDistance(filtered_positions[k], gt_positions_drawn[k],
                                                                    meters_per_degree_lat, meters_per_degree_lng));
        if (!gt_err.empty()) {
            cv::Mat err_graph = createErrorGraph(gt_err, algorithm_name + " filtered error vs ground truth (m)");
            cv::imwrite(base + "_error_vs_gt.png", err_graph);
            cv::imshow("Error vs Ground Truth", err_graph);
        }
        std::cout << "   Snapshot saved: " << base << "_{navigation,innovation,error_vs_gt}.png" << std::endl;
    }

    std::cout << "\nPress any key to close (closes automatically in "
              << kEndOfRunWindowTimeoutMs / 1000 << " s)..." << std::endl;
    cv::waitKey(kEndOfRunWindowTimeoutMs);
    cv::destroyAllWindows();
}
