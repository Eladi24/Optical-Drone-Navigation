#pragma once

#include <string>
#include <utility>
#include <vector>
#include "HaifaSamples.hpp"
#include "GlobalLocator.hpp"

// ---------------------------------------------------------------------------
// Interactive ground-truth annotation tool.
//
// For a given Haifa sample, opens the video (with a fixed crosshair at frame
// centre -- the drone's nadir ground position, since the footage is
// straight-down) alongside its satellite map. The user scrubs to a frame
// where a recognizable feature sits under the crosshair and clicks that same
// point on the map. Converted to lat/lng using the exact same
// CoordinateUtils / mpp / center parameters as the navigation pipeline, so
// the recorded ground truth is directly comparable to telemetry CSVs
// produced by processVideoNavigation().
//
// Output: "CSV Files/ground_truth_<sample_name>.csv"
//   Frame,Time_Sec,Lat,Lng,Label
// ---------------------------------------------------------------------------
void runGroundTruthAnnotator(const HaifaSampleConfig& cfg);

// ---------------------------------------------------------------------------
// Reads "CSV Files/ground_truth_<sample_name>.csv" (if it exists) and
// returns its earliest-frame point as an initialization estimate.
//
// Used to bypass GlobalLocator + the manual click-to-confirm UI during
// testing: once a verified starting position already exists from ground-
// truth annotation, re-deriving it automatically (GlobalLocator, often
// inaccurate) or manually (imprecise, different every run) only adds noise
// to the very thing being evaluated. Returns {success=false} if no ground
// truth file exists for this sample, so callers should fall back to the
// normal GlobalLocator + manual-selection flow in that case.
// ---------------------------------------------------------------------------
InitializationData readGroundTruthStart(const std::string& sample_name);

// ---------------------------------------------------------------------------
// Reads "CSV Files/ground_truth_<sample_name>.csv" into a vector indexed by
// Frame, i.e. by the 0-based frame index processVideoNavigation()'s
// frame_idx uses -- same indexing convention as
// TelemetryImporter::loadTelemetryFrameTimes(). Frames with no ground-truth
// row are left as {0.0, 0.0}, matching the sentinel already used for
// raw_positions/filtered_positions gaps in VideoProcessing.cpp's path
// drawing. Works for both dense (UAV-VisLoc, one row per frame) and sparse
// (Haifa, a handful of manually-annotated frames) ground truth -- the caller
// just skips segments where either endpoint is the sentinel.
// Returns an empty vector if the file doesn't exist.
// ---------------------------------------------------------------------------
//
// Spans listed for this sample in the ground-truth exclusion table (dataset label defects, see below) are
// reset to the {0.0, 0.0} sentinel, so every consumer -- the live view's truth panel, the R@k / PDM@K
// telemetry columns, and the end-of-run error graph -- treats them as unlabelled, exactly like the Python
// scorers do (2026-12-01; before that only Python excluded them).
// ---------------------------------------------------------------------------
std::vector<std::pair<double, double>> loadGroundTruthPath(
    const std::string& sample_name, const std::string& exclusions_path = "data/ground_truth_exclusions.csv");

// ---------------------------------------------------------------------------
// Ground-truth exclusion table (data/ground_truth_exclusions.csv, tracked in git; the Python twin is
// scripts/gt_exclusions.py). Columns sample,first_frame,last_frame,reason; frames are 0-based video
// indices, inclusive; '#' lines are comments. Returns the spans for `sample_name` (empty if none).
// A missing table prints a warning and returns {} (Haifa / sims don't need it); a malformed row throws,
// because a silently ignored exclusion would put mislabelled frames back into the scores.
// ---------------------------------------------------------------------------
struct GroundTruthExclusion {
    int first_frame;
    int last_frame;
    std::string reason;
};
std::vector<GroundTruthExclusion> loadGroundTruthExclusions(const std::string& sample_name,
                                                            const std::string& exclusions_path);
