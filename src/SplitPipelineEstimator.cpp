#include "StageProfiler.hpp"
#include <chrono>
#include <set>
#include "SplitPipelineEstimator.hpp"
#include "CoordinateUtils.hpp"
#include "SyncBarrier.hpp"
#include "VideoProcessing.hpp"  // kReferenceCropMeters
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>

namespace {
// One candidate crop match per task -- unlike ORBFeatureEstimator's own chunked-range-of-crops
// worker (built for a much larger, whole-database Stage 1 pass), top_k here is typically small
// (10), so a 1-task-per-candidate split is simple and already exposes all the real parallelism
// available per frame; extra tasks beyond pool_.threadCount() just queue.
struct MatchTaskData {
    IMatchingStage*       matching;
    const cv::Mat*        drone_view;
    const ReferenceCrop*  crop;
    int                   crop_idx;
    SyncBarrier*          barrier;
    MatchResult           result;  // output, written exclusively by this task's own thread
};

void* matchCandidateWorker(void* arg)
{
    auto* d = static_cast<MatchTaskData*>(arg);
    d->result = d->matching->match(*d->drone_view, *d->crop);
    d->barrier->signal();
    return nullptr;
}
}  // namespace

SplitPipelineEstimator::SplitPipelineEstimator(std::unique_ptr<IRetrievalStage> retrieval,
                                                std::unique_ptr<IMatchingStage> matching,
                                                std::string name,
                                                int top_k,
                                                int num_threads,
                                                std::unique_ptr<IMatchingStage> refiner)
    : retrieval_(std::move(retrieval))
    , matching_(std::move(matching))
    , refiner_(std::move(refiner))
    , name_(std::move(name))
    , top_k_(top_k)
    , pool_(static_cast<size_t>(std::max(1, num_threads)))
{
}

void SplitPipelineEstimator::precompute(const std::vector<ReferenceCrop>& crops)
{
    retrieval_->buildIndex(crops);
}

void SplitPipelineEstimator::setFeatureMask(const cv::Mat& mask)
{
    retrieval_->setFeatureMask(mask);
    matching_->setFeatureMask(mask);
    if (refiner_) refiner_->setFeatureMask(mask);
}

void SplitPipelineEstimator::setGeoReference(double mpp, double meters_per_degree_lat,
                                              double meters_per_degree_lng)
{
    mpp_ = mpp;
    meters_per_degree_lat_ = meters_per_degree_lat;
    meters_per_degree_lng_ = meters_per_degree_lng;
}

bool SplitPipelineEstimator::enableCandidateRecentring(const cv::Mat& map, double center_lat, double center_lng,
                                                       int center_x, int center_y, int passes)
{
    if (passes < 1 || map.empty() || refiner_ || !matching_->supportsUncachedReference()) return false;
    recentre_passes_ = passes;
    recentre_map_    = map;
    map_center_lat_  = center_lat;
    map_center_lng_  = center_lng;
    map_center_x_    = center_x;
    map_center_y_    = center_y;
    return true;
}

// Mirrors scripts/av1_recentre_diag.py: project the frame centre through the candidate's homography,
// cut a new crop of the grid's size centred there (same referenceCropRect as the grid), re-match it.
// A candidate whose projection leaves the map or whose re-match fails gets an empty match (drops out).
SplitPipelineEstimator::Recentred SplitPipelineEstimator::recentre(const cv::Mat& drone_view,
                                                                   const ReferenceCrop& grid_crop,
                                                                   const MatchResult& first) const
{
    Recentred cur{grid_crop, first};
    if (mpp_ <= 0.0) return cur;
    const double crop_m = reference_crop_meters_ > 0 ? reference_crop_meters_ : kReferenceCropMeters;
    const int crop_px = static_cast<int>(std::round(crop_m / mpp_));

    for (int pass = 0; pass < recentre_passes_; ++pass) {
        if (cur.match.homography.empty() || cur.match.inliers == 0) break;
        std::vector<cv::Point2f> src{cv::Point2f(drone_view.cols / 2.0f, drone_view.rows / 2.0f)};
        std::vector<cv::Point2f> dst;
        cv::perspectiveTransform(src, dst, cur.match.homography);
        // Map pixel of the crop centre, then offset by where the frame centre landed in the crop --
        // the same crop-centre convention estimatePosition()'s position projection uses.
        const cv::Point crop_centre_px = CoordinateUtils::latLngToPixel(
            cur.crop.coordinates.first, cur.crop.coordinates.second, map_center_lat_, map_center_lng_,
            map_center_x_, map_center_y_, mpp_, meters_per_degree_lat_, meters_per_degree_lng_);
        const double mx = crop_centre_px.x + (dst[0].x - cur.crop.image.cols / 2.0);
        const double my = crop_centre_px.y + (dst[0].y - cur.crop.image.rows / 2.0);
        if (!std::isfinite(mx) || !std::isfinite(my) || std::abs(mx) > 1e7 || std::abs(my) > 1e7)
            return Recentred{grid_crop, MatchResult{}};
        const cv::Point centre(static_cast<int>(std::lround(mx)), static_cast<int>(std::lround(my)));
        const cv::Rect rect = referenceCropRect(centre, crop_px, recentre_map_.size());
        if (rect.empty()) return Recentred{grid_crop, MatchResult{}};

        ReferenceCrop crop(CoordinateUtils::pixelToLatLng(centre.x, centre.y, map_center_lat_, map_center_lng_,
                                                          map_center_x_, map_center_y_, mpp_,
                                                          meters_per_degree_lat_, meters_per_degree_lng_),
                           recentre_map_(rect).clone());
        MatchResult m = matching_->matchUncachedReference(drone_view, crop);
        if (m.homography.empty() || m.inliers == 0) return Recentred{grid_crop, MatchResult{}};
        cur = Recentred{std::move(crop), std::move(m)};
    }
    return cur;
}

PositionEstimate SplitPipelineEstimator::estimatePosition(
    const cv::Mat& drone_view,
    const std::vector<ReferenceCrop>& reference_crops,
    const std::pair<double, double>& last_position)
{
    if (drone_view.empty() || reference_crops.empty()) {
        PositionEstimate result(last_position, 0.0, -1);
        result.measurement_valid = false;
        return result;
    }

    if (StageProfiler::enabled()) {
        // Query-frame buffer-address reuse check: the DISK/XFeat feature caches are keyed by
        // cv::Mat::data and never evicted, so a frame reusing a previous frame's address would
        // silently get that frame's features (2026-11-17 hypothesis).
        static std::set<const uchar*> seen;
        const bool is_new = seen.insert(drone_view.data).second;
        StageProfiler::add(is_new ? "z query buffer address: new" : "z query buffer address: REUSED", 0.0);
    }
    // Drop any stale query-feature cache entry at this frame's buffer address (see
    // IMatchingStage::beginFrame) BEFORE retrieval/matching touch the frame.
    matching_->beginFrame(drone_view);
    if (refiner_) refiner_->beginFrame(drone_view);

    std::vector<int> candidate_indices;
    { StageProfiler::ScopedStage s("3a retrieval (total)"); candidate_indices = retrieval_->retrieve(drone_view, top_k_); }
    if (candidate_indices.empty()) {
        PositionEstimate result(last_position, 0.3, -1);
        result.measurement_valid = false;
        return result;
    }

    int best_idx     = -1;
    int best_inliers = 0;
    cv::Mat best_H;
    // Every candidate the matching stage verified, not just the winner --
    // feeds recall@k instrumentation (VideoProcessing.cpp) and
    // ParticleFilter's multi-hypothesis update, same as ORBFeatureEstimator.
    std::vector<std::pair<std::pair<double, double>, double>> surviving_candidates;

    // Reduce a completed set of per-candidate MatchResults down to best_idx/best_inliers/best_H
    // and surviving_candidates -- shared by both the threaded and sequential paths below so the
    // selection logic (and therefore the numbers) is identical either way.
    // `matched_crop` = the crop the homography maps into: the grid crop itself, or its re-centred
    // replacement. Candidate coordinates stay the GRID crop's, so recall@k keeps its meaning.
    const ReferenceCrop* best_crop = nullptr;
    // Frame centre through a candidate's homography -> lat/lng (the crop centre when the projection leaves the crop
    // by > 0.75 crop) -- the winner's position below uses exactly this.
    const double crop_m_lim = reference_crop_meters_ > 0 ? reference_crop_meters_ : kReferenceCropMeters;
    auto project = [&](const cv::Mat& H, const ReferenceCrop& crop) {
        std::pair<double, double> pos = crop.coordinates;
        if (mpp_ <= 0.0) return pos;
        std::vector<cv::Point2f> src{cv::Point2f(drone_view.cols / 2.0f, drone_view.rows / 2.0f)}, dst;
        cv::perspectiveTransform(src, dst, H);
        const double ox = std::abs(dst[0].x - crop.image.cols / 2.0) * mpp_;
        const double oy = std::abs(dst[0].y - crop.image.rows / 2.0) * mpp_;
        if (ox <= crop_m_lim * 0.75 && oy <= crop_m_lim * 0.75)
            pos = CoordinateUtils::pixelToLatLng(static_cast<int>(dst[0].x), static_cast<int>(dst[0].y),
                                                 crop.coordinates.first, crop.coordinates.second,
                                                 crop.image.cols / 2, crop.image.rows / 2,
                                                 mpp_, meters_per_degree_lat_, meters_per_degree_lng_);
        return pos;
    };
    std::vector<std::pair<std::pair<double, double>, int>> projected;   // (position, inliers) per verified candidate
    auto consider = [&](int idx, const MatchResult& m, const ReferenceCrop& matched_crop) {
        if (idx < 0 || m.homography.empty() || m.inliers == 0) return;
        surviving_candidates.push_back({reference_crops[idx].coordinates,
                                         static_cast<double>(m.inliers)});
        projected.push_back({project(m.homography, matched_crop), m.inliers});
        if (m.inliers > best_inliers) {
            best_inliers = m.inliers;
            best_idx     = idx;
            best_H       = m.homography;
            best_crop    = &matched_crop;
        }
    };
    // Per-candidate first-pass results, in candidate order, reduced by consider() below.
    std::vector<std::pair<int, MatchResult>> first_pass;

    auto t_match0 = std::chrono::steady_clock::now();
    if (matching_->isThreadSafe()) {
        // Run match() for every retrieved candidate concurrently -- see
        // DiskLightGlueMatching::isThreadSafe()'s own comment for why this exists (CPU-only
        // LightGlue inference is too slow per-candidate otherwise) and why it's safe (per-image
        // feature cache protected by its own rwlock, Ort::Session::Run() is documented
        // thread-safe for concurrent calls on the same session). Every OTHER matching stage
        // still takes the sequential branch below, byte-for-byte unchanged.
        std::vector<int> valid_indices;
        valid_indices.reserve(candidate_indices.size());
        for (int idx : candidate_indices)
            if (idx >= 0 && idx < static_cast<int>(reference_crops.size()))
                valid_indices.push_back(idx);

        if (!valid_indices.empty()) {
            const int n = static_cast<int>(valid_indices.size());
            SyncBarrier barrier(n);
            std::vector<MatchTaskData> tasks(n);
            for (int i = 0; i < n; ++i) {
                tasks[i].matching   = matching_.get();
                tasks[i].drone_view = &drone_view;
                tasks[i].crop       = &reference_crops[valid_indices[i]];
                tasks[i].crop_idx   = valid_indices[i];
                tasks[i].barrier    = &barrier;
                pool_.enqueue(matchCandidateWorker, &tasks[i]);
            }
            barrier.wait();  // blocks until all n tasks have signalled

            for (const auto& t : tasks) first_pass.emplace_back(t.crop_idx, t.result);
        }
    } else {
        for (int idx : candidate_indices) {
            if (idx < 0 || idx >= static_cast<int>(reference_crops.size())) continue;
            first_pass.emplace_back(idx, matching_->match(drone_view, reference_crops[idx]));
        }
    }

    if (StageProfiler::enabled())
        StageProfiler::add("3b matching, all candidates (wall)",
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_match0).count());

    // Candidate re-centring (opt-in): replace each candidate's (crop, match) by its re-centred one and
    // rank on THOSE inliers. Sequential: only matchers without isThreadSafe() support it today.
    std::vector<Recentred> recentred;
    if (recentre_passes_ > 0) {
        auto t_rc0 = std::chrono::steady_clock::now();
        recentred.reserve(first_pass.size());  // no reallocation: consider() keeps pointers into it
        for (const auto& [idx, m] : first_pass)
            recentred.push_back(recentre(drone_view, reference_crops[idx], m));
        if (StageProfiler::enabled())
            StageProfiler::add("3c re-centring (wall)",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rc0).count());
        for (size_t i = 0; i < first_pass.size(); ++i)
            consider(first_pass[i].first, recentred[i].match, recentred[i].crop);
    } else {
        for (const auto& [idx, m] : first_pass) consider(idx, m, reference_crops[idx]);
    }

    // No candidate produced a geometrically consistent homography -- no real
    // measurement this frame. Same honest-reporting contract as
    // ORBFeatureEstimator (STRATEGY.md Sec 4.3 #2): let the Kalman filter
    // predict instead of returning a known-bad guess dressed as low-confidence.
    if (best_idx == -1) {
        PositionEstimate result(last_position, 0.0, -1);
        result.measurement_valid = false;
        return result;
    }

    // Optional pose refinement: `matching_` has chosen the winning crop by
    // inlier count; if a `refiner_` is configured, re-match that ONE crop with
    // it and, when it yields a usable homography, project through that instead.
    // The refiner is not a discriminator -- confidence and candidate ranking
    // stay entirely `matching_`'s. Motivated by CLAUDE.md's "Option A" log:
    // dense DINOv2 matching gives a much tighter pose (~35m vs ~74m PDM@5) on an
    // already-correctly-chosen crop but cannot pick the crop itself.
    if (refiner_) {  // never combined with re-centring (enableCandidateRecentring refuses), so best_crop is the grid crop
        MatchResult r = refiner_->match(drone_view, reference_crops[best_idx]);
        if (!r.homography.empty() && r.inliers > 0)
            best_H = r.homography;
    }

    // Continuous position refinement: project the drone frame's center
    // through the winning homography instead of returning the matched
    // crop's centroid (STRATEGY.md Sec 4.2) -- identical logic to
    // ORBFeatureEstimator::estimatePosition().
    std::pair<double, double> refined_position = best_crop->coordinates;
    if (mpp_ > 0.0) {
        const cv::Mat& crop_image = best_crop->image;
        std::vector<cv::Point2f> src{cv::Point2f(drone_view.cols / 2.0f, drone_view.rows / 2.0f)};
        std::vector<cv::Point2f> dst;
        cv::perspectiveTransform(src, dst, best_H);

        double offset_px_x = std::abs(dst[0].x - crop_image.cols / 2.0);
        double offset_px_y = std::abs(dst[0].y - crop_image.rows / 2.0);
        double offset_m_x  = offset_px_x * mpp_;
        double offset_m_y  = offset_px_y * mpp_;

        const double crop_m = reference_crop_meters_ > 0 ? reference_crop_meters_ : kReferenceCropMeters;
        if (offset_m_x <= crop_m * 0.75 && offset_m_y <= crop_m * 0.75) {
            refined_position = CoordinateUtils::pixelToLatLng(
                static_cast<int>(dst[0].x), static_cast<int>(dst[0].y),
                best_crop->coordinates.first,
                best_crop->coordinates.second,
                crop_image.cols / 2, crop_image.rows / 2,
                mpp_, meters_per_degree_lat_, meters_per_degree_lng_);
        }
    }

    const double confidence = std::min(1.0, 0.3 + (best_inliers / 30.0) * 0.7);

    PositionEstimate result(refined_position, confidence, best_idx);
    result.candidates = std::move(surviving_candidates);
    result.inliers     = best_inliers;

    // Anchor-side evidence (telemetry only; nothing above depends on it). Runner-up = strongest candidate projected
    // > 150 m (the recall@k "correct" radius) from the winner: a look-alike elsewhere.
    for (const auto& [pos, inl] : projected) {
        const double dn = (pos.first - refined_position.first) * meters_per_degree_lat_;
        const double de = (pos.second - refined_position.second) * meters_per_degree_lng_;
        const double d = std::hypot(dn, de);
        if (d > 150.0 && inl > result.runner_up_inliers) {
            result.runner_up_inliers = inl;
            result.runner_up_dist_m = d;
        }
    }
    if (!best_H.empty() && std::abs(best_H.at<double>(2, 2)) > 1e-12) {
        const double w = best_H.at<double>(2, 2);
        const cv::Matx22d A(best_H.at<double>(0, 0) / w, best_H.at<double>(0, 1) / w,
                            best_H.at<double>(1, 0) / w, best_H.at<double>(1, 1) / w);
        cv::Mat sv;
        cv::SVD::compute(cv::Mat(A), sv, cv::SVD::NO_UV);
        result.h_scale = std::sqrt(std::abs(A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0)));
        result.h_rot_deg = std::atan2(A(1, 0) - A(0, 1), A(0, 0) + A(1, 1)) * 180.0 / M_PI;
        result.h_aniso = sv.at<double>(1) > 1e-12 ? sv.at<double>(0) / sv.at<double>(1) : 0.0;
    }
    return result;
}
