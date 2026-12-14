#pragma once

#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Converts a UAV-VisLoc flight's own metadata CSV into the pipeline's
// existing CSV schemas, so the rest of the pipeline can consume it exactly
// like Haifa's hand-annotated ground truth, with no downstream changes.
//
// Input format (UAV-VisLoc's <flight>/<flight>.csv, see its README_example.txt):
//   num,filename,date,lat,lon,height,Omega,Kappa,Phi1,Phi2
//   Omega=pitch, Kappa=roll, Phi1/Phi2=yaw (Phi1 has higher confidence).
//
// Output:
//   "CSV Files/ground_truth_<sample_name>.csv"  (Frame,Time_Sec,Lat,Lng,Label)
//     -- same schema Haifa's manual annotator produces, so readGroundTruthStart()
//        and scripts/evaluate_ground_truth.py work completely unchanged. Frame is
//        the 0-based video index (the image FILENAME's number minus 1 -- NOT the CSV's
//        "num", which skips 221-260 on flight 08) -- the same index
//        the assembled video, VideoProcessing's frame_idx and video_telemetry CSVs use
//        (Haifa's annotator is 0-based too). Label holds the image filename.
//   "CSV Files/telemetry_<sample_name>.csv"     (Frame,Time_Sec,Lat,Lng,Alt,Heading)
//     -- denser per-frame companion (every row, not just a "Label"-worthy subset;
//        UAV-VisLoc already has one row per image so in practice this has the
//        same row count as the ground-truth file, but keeps the two concerns --
//        "a verified point in the existing schema" vs. "camera-model input" --
//        separate). Heading is Phi1, exported for future use but not yet
//        consumed anywhere (not wired into the Kalman filter in this pass --
//        its sign/reference-frame convention relative to CoordinateUtils'
//        heading hasn't been verified, and getting that wrong would silently
//        corrupt filtering in a way indistinguishable from a real accuracy
//        problem, exactly the ambiguity this dataset pivot exists to remove).
//
// Time_Sec in both files is the row's capture timestamp minus the first row's,
// so it starts at 0 like a video's own frame_idx/fps clock -- and is real,
// not assumed-constant, which is what processVideoNavigation()'s optional
// frame_times_sec parameter is for (capture intervals in this dataset vary,
// e.g. survey-flight turnarounds take much longer between frames).
// ---------------------------------------------------------------------------
struct TelemetryImportResult {
    bool   success;
    int    frame_count;
    double mean_altitude_m;   // mean of the height column; <=0 if unavailable
    // Ground-truth integrity (2026-11-29): flight 06's label file has a timestamp inversion (row 93: 11:06 -> 10:29,
    // then repeated positions) after which ~80 stills' GPS labels are 6 stills behind the images, scoring correct
    // estimates ~360 m wrong. Counted here and warned about loudly; nothing is changed or dropped.
    int timestamp_inversions = 0;   // rows whose timestamp is earlier than the previous row's
    int repeated_positions   = 0;   // rows with lat/lon identical to the previous row (normal on AerialVL: GPS < 2 Hz)
};

TelemetryImportResult importUavVisLocTelemetry(const std::string& csv_path,
                                                const std::string& sample_name);

// Reads back "CSV Files/telemetry_<sample_name>.csv" (written by
// importUavVisLocTelemetry above) into a vector indexed by Frame, i.e.
// by the 0-based frame index the assembled video's frame_idx uses. Pass the
// result to processVideoNavigation()'s frame_times_sec parameter. Returns an
// empty vector if the file doesn't exist or has no rows.
std::vector<double> loadTelemetryFrameTimes(const std::string& sample_name);

// Same indexing convention as loadTelemetryFrameTimes() above, but reads the
// Heading (Phi1) column instead of Time_Sec -- for processVideoNavigation()'s
// frame_headings_deg parameter (STRATEGY.md Phase 2 telemetry-as-prior
// pre-warp). Returns an empty vector if the file doesn't exist or has no rows.
std::vector<double> loadTelemetryHeadings(const std::string& sample_name);

// Looks up a satellite map's real-world bounding box from UAV-VisLoc's own
// satellite_coordinates_range.csv (format: mapname,LT_lat_map,LT_lon_map,
// RB_lat_map,RB_lon_map,region -- see README_example.txt).
struct SatelliteBounds {
    bool   success;
    double lt_lat, lt_lon, rb_lat, rb_lon;
};

SatelliteBounds readUavVisLocSatelliteBounds(const std::string& coords_csv_path,
                                             const std::string& map_name);

// Per-still sensor record for the C++ stills VO (StillsVisualOdometry.hpp, 2026-11-29). Non-GNSS only.
struct StillSensors {
    double agl_m = 0;        // altitude above ground (AGL file, else telemetry height -- as stills_odometry_fusion.load_flight)
    double omega_rad = 0;    // attitude (pitch)
    double kappa_rad = 0;    // attitude (roll)
    double heading_rad = 0;  // compass Phi1
    double time_s = 0;       // capture clock: seconds since the track's first still (a clock, not GNSS)
};
struct StillRecord {
    int num = 0;             // the CSV's `num` (VO CSV From_Num/To_Num key)
    std::string filename;
    int video_idx = -1;      // 0-based video index = filename number - 1 (never num - 1: flight 08)
    StillSensors s;
};
// Rows of a UAV-VisLoc-format flight CSV (num,filename,date,lat,lon,height,Omega,Kappa,Phi1,Phi2; AerialVL samples use
// the same format) in file order. lat/lon are NOT read. AGL from `agl_csv` (Num,Height,Terrain,AGL) when that file
// exists, else `height`. Throws std::runtime_error on a missing/malformed flight CSV or an AGL file lacking a still.
std::vector<StillRecord> loadStillSensorTrack(const std::string& flight_csv, const std::string& agl_csv);
