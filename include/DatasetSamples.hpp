#pragma once

#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------
// Per-sample configuration for a telemetry-labeled validation dataset (see
// CLAUDE.md's "Strategic Direction" -- validating the pipeline against real
// GPS ground truth before continuing to chase Haifa's content-mismatch
// problem). Mirrors HaifaSamples.hpp's HaifaSampleConfig pattern, but this
// data source brings its own pre-referenced satellite map and per-frame
// telemetry instead of a live Google Maps fetch and no telemetry at all --
// see runDatasetPipelineForSample() in Main.cpp for how the two paths diverge.
//
// Currently populated for UAV-VisLoc (github.com/IntelliSensing/UAV-VisLoc):
// real drone imagery with per-image lat/lng/altitude/pose, matched against a
// high-resolution satellite GeoTIFF, organized as one folder per flight.
// ---------------------------------------------------------------------------
struct DatasetSampleConfig {
    std::string sample_name;     // e.g. "uavvisloc_03" -- keys ground_truth_*.csv etc.
    std::string location_name;   // e.g. "uavvisloc"

    // UAV-VisLoc flight folder layout (see Datasets/UAV_VisLoc_dataset/README_dataset.txt):
    std::string image_dir;       // .../<flight>/drone
    std::string image_prefix;    // "<flight>", e.g. "03" -- files are <prefix>_%04d.JPG
    int         frame_count;     // number of drone images in the flight
    std::string telemetry_csv;   // .../<flight>/<flight>.csv

    // Satellite reference map: pre-converted once via
    // scripts/convert_uavvisloc_satellite.py (the raw GeoTIFF is too large to
    // decode directly -- see that script's docstring), geo-referenced against
    // the dataset's own bounding-box CSV.
    std::string satellite_png;   // Images/map_clean_uavvisloc_<flight>.png
    std::string coords_csv;      // .../satellite_ coordinates_range.csv
    std::string map_name;        // lookup key into coords_csv, e.g. "03.tif"

    // Synthetic assembled video (see DatasetVideoAssembler.hpp) -- cached like
    // Haifa's preprocessed video.
    std::string video_path;      // Videos/dataset_<sample_name>.avi

    // KF-VO causal-consensus window (2026-11-29, live stills VO; was carried by the VO replay file's header):
    // < 0 -> +-10 stills (UAV-VisLoc, ~3 s capture); >= 0 -> metres of odometry path either side (AerialVL 2 Hz: 870 m,
    // the distance +-10 stills span on UAV-VisLoc -- CLAUDE.md "Distances, not frame counts").
    double consensus_half_m = -1.0;

    // false = the telemetry heading is a placeholder (AerialVL) or camera-derived, not a compass: the KF-VO
    // compass-deviation states (2026-12-15) must stay off.
    bool has_compass = true;
};

// Flight 03 (Taizhou-1): re-enabled as part of STRATEGY.md Phase 0's dev
// split (dev = flights 01 + 03, per STRATEGY.md Sec 6.1). Its map covers
// ~64 km^2 (vs. flight 01's ~20 km^2) -- a much bigger reference-crop
// database to search every frame -- so full-flight runs are noticeably
// slower than flight 01's; that's expected, not a regression. Its own
// pre-fix baseline numbers are already captured in CLAUDE.md's Investigation
// Log for comparison against the Phase 0 fixes.
//
// Points at the full UAV_VisLoc_dataset bundle, not the old 2GB
// UAV_VisLoc_example sample tier (that folder was deleted as part of the
// consolidation flagged in CLAUDE.md's "What Still Needs to Be Done" #9 --
// this left the config dangling until fixed here) -- map_name follows the
// full bundle's "satelliteNN.tif" convention, not the example tier's bare
// "NN.tif" (see the flight 01 comment below for why that distinction
// matters).
inline std::vector<DatasetSampleConfig> getFlight03Sample() { return {{
    "uavvisloc_03", "uavvisloc",
    "Datasets/UAV_VisLoc_dataset/03/drone", "03", 768,
    "Datasets/UAV_VisLoc_dataset/03/03.csv",
    "Images/map_clean_uavvisloc_03.png",  // ~1.19 m/px -- see flight 01's comment below re: reverting from _fine
    "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
    "satellite03.tif",
    "Videos/dataset_uavvisloc_03.avi",
}}; }

inline std::vector<DatasetSampleConfig> getDatasetSamples() {
    std::vector<DatasetSampleConfig> samples;

    // Flight 01 (Changjiang-20): second flight tested specifically to
    // separate "flight 03 is content-hard" from "the pipeline is
    // broken" -- see CLAUDE.md Investigation Log. Content is a river/
    // dockside/mixed-density urban scene, visually more heterogeneous
    // than flight 03's repetitive apartment-block housing. Note the
    // full downloaded dataset's satellite_coordinates_range.csv uses
    // "satelliteNN.tif" as its mapname column (map_name below), unlike
    // the example tier's bare "NN.tif" -- readUavVisLocSatelliteBounds()
    // does an exact string match, so this must match verbatim.
    samples.push_back({
        "uavvisloc_01", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/01/drone", "01", 817,
        "Datasets/UAV_VisLoc_dataset/01/01.csv",
        // ~1.19 m/px (target-mpp 1.0 default). Was briefly regenerated at
        // ~0.6 m/px to test whether map/video resolution mismatch was
        // the dominant UAV-VisLoc accuracy bottleneck -- it wasn't
        // (flat-to-worse results, see CLAUDE.md Investigation Log's
        // "Resolution-gap experiment"), so reverted back to the coarser
        // map: same accuracy, ~4x fewer pixels per reference crop, and
        // meaningfully faster full-flight runs with no downside found.
        "Images/map_clean_uavvisloc_01.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite01.tif",
        "Videos/dataset_uavvisloc_01.avi",
    });

    for (auto& s : getFlight03Sample())
        samples.push_back(std::move(s));

    // 2026-11-22 Tier-1 map-resolution test: flight 01 against the ~0.6 m/px map (exactly 2x the
    // baseline's pixels, same GeoTIFF, same bounds, anisotropy-corrected), everything else identical.
    // The earlier "resolution ruled out" result predates the HFOV/AGL, stale-cache and pre-warp fixes.
    // Name deliberately avoids the "uavvisloc_01" substring (see the esri note below). Shares the
    // cached video, so the altitude/mask caches (keyed on the video path) are shared too.
    samples.push_back({
        "fine01", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/01/drone", "01", 817,
        "Datasets/UAV_VisLoc_dataset/01/01.csv",
        "Images/map_clean_uavvisloc_01_fine.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite01.tif",
        "Videos/dataset_uavvisloc_01.avi",
    });

    // STRATEGY.md Phase 1 ("clean reference imagery" -- see CLAUDE.md's
    // Phase 1 Investigation Log entry): same flights, same telemetry, same
    // assembled video (video_path deliberately points at the SAME cached
    // .avi as the "uavvisloc_01"/"uavvisloc_03" entries above -- video
    // assembly is independent of which satellite source is used, and
    // assembleDatasetVideo() is cached on that path already existing, so
    // this reuses it instead of re-assembling ~800 images again). Only the
    // satellite reference map differs: Esri World Imagery instead of the
    // dataset's own GeoTIFF, fetched via scripts/fetch_esri_imagery.py at
    // the IDENTICAL bounding box and pixel dimensions (so identical mpp) as
    // the baseline map it's being compared against -- imagery provenance is
    // the one deliberately changing variable.
    //
    // sample_name deliberately does NOT contain "uavvisloc_01"/"uavvisloc_03"
    // as a substring: argv[3]'s dataset-mode filter (Main.cpp) does a plain
    // substring match against sample_name (documented there -- lets
    // run_benchmark.py pass e.g. "01" to mean flight 01), so a name like
    // "uavvisloc_01_esri" would silently ALSO match the existing baseline
    // command `--flights uavvisloc_01,uavvisloc_03`, corrupting reproduction
    // of the already-recorded Phase 0 baseline. "esri01"/"esri03" avoid that.
    samples.push_back({
        "esri01", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/01/drone", "01", 817,
        "Datasets/UAV_VisLoc_dataset/01/01.csv",
        "Images/map_clean_esri_01.png",
        "Datasets/esri_coordinates_range.csv",
        "esri01",
        "Videos/dataset_uavvisloc_01.avi",
    });
    samples.push_back({
        "esri03", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/03/drone", "03", 768,
        "Datasets/UAV_VisLoc_dataset/03/03.csv",
        "Images/map_clean_esri_03.png",
        "Datasets/esri_coordinates_range.csv",
        "esri03",
        "Videos/dataset_uavvisloc_03.avi",
    });

    // STRATEGY.md Phase 2 prerequisite: the 3 validation flights promised by
    // STRATEGY.md Sec 6.1 ("3 more, choose in Phase 0") but never assigned --
    // Phase 0 explicitly deferred this. Picked from the 9 remaining UAV-VisLoc
    // flights by the same altitude-spread AGL-plausibility check that ruled
    // out flights 05/06/11 when flight 01 was originally chosen as the
    // second dev flight (large/ambiguous spread -> `height` may be MSL, not
    // AGL, over mountainous terrain -- would silently corrupt GSD/footprint
    // math): all of 02/04/07/08/09/10 have tight spreads (<10m) and are
    // AGL-plausible. Chose 04 (Taizhou-6, 738 frames) -- deliberately the
    // same broad region as dev flight 03, testing whether a fix that worked
    // there holds up on a second, independent flight nearby, not just the
    // one it was tuned against -- plus 08 (Huzhou-3, 1033 frames) and 10
    // (Huailai, 144 frames, smaller sample but a genuinely new region), both
    // real generalization tests since neither region appears in the dev set.
    // Flight 07 (only 30 frames) and 09 (same region as 08) were considered
    // and passed over -- see CLAUDE.md's Phase 2 Investigation Log for the
    // full comparison table. Held-out (sealed until Phase 4, per Sec 6.1):
    // {02, 05, 06, 07, 09, 11} -- note 05/06/11 carry the same
    // altitude-ambiguity caveat that excluded them here, so Phase 4 should
    // treat results on those three with that in mind, not as a fresh
    // problem to solve then.
    samples.push_back({
        "uavvisloc_04", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/04/drone", "04", 738,
        "Datasets/UAV_VisLoc_dataset/04/04.csv",
        "Images/map_clean_uavvisloc_04.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite04.tif",
        "Videos/dataset_uavvisloc_04.avi",
    });
    samples.push_back({
        "uavvisloc_08", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/08/drone", "08", 1033,
        "Datasets/UAV_VisLoc_dataset/08/08.csv",
        "Images/map_clean_uavvisloc_08.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite08.tif",
        "Videos/dataset_uavvisloc_08.avi",
    });
    samples.push_back({
        "uavvisloc_10", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/10/drone", "10", 144,
        "Datasets/UAV_VisLoc_dataset/10/10.csv",
        "Images/map_clean_uavvisloc_10.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite10.tif",
        "Videos/dataset_uavvisloc_10.avi",
    });

    // STRATEGY.md Phase 4 gate: the held-out set itself (Sec 6.1), unsealed for
    // the first time here. {02, 05, 06, 07, 09, 11} minus flight 09 -- its
    // satellite coverage is 4 separate GeoTIFF tiles (satellite09_01-01.tif
    // etc.), unlike every other flight's single file, and
    // convert_uavvisloc_satellite.py only accepts one --tif path; deferred
    // rather than writing untested multi-tile stitching code on the critical
    // path of the first-ever held-out gate run (see CLAUDE.md's Phase 4 gate
    // Investigation Log). Frame counts confirmed directly from each flight's
    // drone/ directory, not assumed. Altitude spread (telemetry `height`
    // column, own per-flight <NN>.csv) checked directly for all 5, not just
    // cited from the original dev/validation assignment's flag: 02 (6.3m
    // spread) and 07 (0.7m spread, only 30 frames -- a tiny ~0.03km^2 survey
    // patch) are AGL-plausible, same as every dev/validation flight. 05
    // (11.8m spread but ~2310m ABSOLUTE height), 06 (343.0m spread), and 11
    // (603.7m spread, ~1970-2570m absolute) are essentially certainly MSL,
    // not AGL, over mountainous terrain (Yunnan/Zhuxi/Shandan) -- the
    // GSD/footprint math these three feed will be measurably wrong, same
    // known-compromised-input category as flight 08's stale reference
    // imagery. Run anyway (per this project's practice of not silently
    // excluding a flight rather than flagging it), but scripts/held_out_gate.py
    // reports these 3 separately from the 2 clean flights, not pooled into
    // one number.
    //
    // Flight 07's entry below is kept (config is correct) even though it
    // could not actually be run: importUavVisLocTelemetry() parses zero rows
    // from its raw 07.csv, which has a different, shorter schema
    // (num,filename,date,lat,lon,height -- 6 columns) than every other
    // flight's (...,Omega,Kappa,Phi1,Phi2 -- 10 columns), confirmed by
    // direct inspection -- a real, one-off anomaly in this specific flight's
    // UAV-VisLoc release, not a config or pipeline bug. Fixing
    // TelemetryImporter's parser to handle a variable column count is a
    // real, separate change, deferred the same way flight 09's tile-
    // stitching was; scripts/held_out_gate.py excludes "07" from both its
    // CLEAN_FLIGHTS and CAUTION_FLIGHTS lists for this reason. See CLAUDE.md's
    // Phase 4 gate Investigation Log.
    samples.push_back({
        "uavvisloc_02", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/02/drone", "02", 1071,
        "Datasets/UAV_VisLoc_dataset/02/02.csv",
        "Images/map_clean_uavvisloc_02.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite02.tif",
        "Videos/dataset_uavvisloc_02.avi",
    });
    samples.push_back({
        "uavvisloc_05", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/05/drone", "05", 473,
        "Datasets/UAV_VisLoc_dataset/05/05.csv",
        "Images/map_clean_uavvisloc_05.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite05.tif",
        "Videos/dataset_uavvisloc_05.avi",
    });
    samples.push_back({
        "uavvisloc_06", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/06/drone", "06", 344,
        "Datasets/UAV_VisLoc_dataset/06/06.csv",
        "Images/map_clean_uavvisloc_06.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite06.tif",
        "Videos/dataset_uavvisloc_06.avi",
    });
    samples.push_back({
        "uavvisloc_07", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/07/drone", "07", 30,
        "Datasets/UAV_VisLoc_dataset/07/07.csv",
        "Images/map_clean_uavvisloc_07.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite07.tif",
        "Videos/dataset_uavvisloc_07.avi",
    });
    samples.push_back({
        "uavvisloc_11", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/11/drone", "11", 590,
        "Datasets/UAV_VisLoc_dataset/11/11.csv",
        "Images/map_clean_uavvisloc_11.png",
        "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv",
        "satellite11.tif",
        "Videos/dataset_uavvisloc_11.avi",
    });

    // AerialVL transfer test (2026-11-23): the two extracted AerialVL sequences, presented in UAV-VisLoc's layout
    // by scripts/prepare_aerialvl.py so the FROZEN pipeline (git tag uavvisloc-v1) runs on them unchanged.
    // av2 = short_trajtr/2023-03-18-16-55-37, av1 = long_trajtr/2023-03-16-18-04-01 (partly dusk). Heading 90
    // (image-top = east), GSD from a GPS-baseline calibration written as an equivalent AGL
    // (CSV Files/agl_uavvisloc_av{1,2}.csv). Map: the large AerialVL GeoTIFF (Google 2023, 0.959 m/px).
    samples.push_back({
        "uavvisloc_av2", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av2/drone", "av2", 498,
        "Datasets/UAV_VisLoc_dataset/av2/av2.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av2.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    samples.push_back({
        "uavvisloc_av1", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av1/drone", "av1", 639,
        "Datasets/UAV_VisLoc_dataset/av1/av1.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av1.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    // av3/av4 (2026-11-24): FRESH test sequences from parts 019-021, never seen by any design decision. Same adapter
    // and conventions as av1/av2. av3 = short_trajtr/2023-03-11-11-48-35 (midday, another day; 921 of 922 frames, one
    // straddles a zip part), av4 = short_trajtr/2023-03-16-16-58-43 (17:02 local; 500 of 501 frames).
    samples.push_back({
        "uavvisloc_av3", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av3/drone", "av3", 921,
        "Datasets/UAV_VisLoc_dataset/av3/av3.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av3.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    samples.push_back({
        "uavvisloc_av4", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av4/drone", "av4", 500,
        "Datasets/UAV_VisLoc_dataset/av4/av4.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av4.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    // av5/av6 (2026-12-01): FRESH, SEALED test sequences (pre-registered sqrtP uncertainty re-test, commit ff82a06; no
    // design decision may use them). av5 = long_trajtr/2023-03-18-12-18-25 (midday, 1170 frames, 4.4 km), av6 =
    // short_trajtr/2023-03-18-16-30-27 (16:33 local, 952 frames, 3.6 km). Same adapter and conventions as av1-av4;
    // all frames present (the extractor now reads frames straddling two zip parts).
    samples.push_back({
        "uavvisloc_av5", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av5/drone", "av5", 1170,
        "Datasets/UAV_VisLoc_dataset/av5/av5.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av5.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    samples.push_back({
        "uavvisloc_av6", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av6/drone", "av6", 952,
        "Datasets/UAV_VisLoc_dataset/av6/av6.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av6.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    // av7/av8 (2026-12-17): the Phase 4 EXIT TEST pair (pre-registered in INVESTIGATION_LOG "Pre-registration: (c) step 2"
    // + the exit-test entry; sealed from download until the user opened it 2026-12-17; one look). av7 =
    // short_trajtr/2023-03-18-16-43-16 (late afternoon, 1205 frames), av8 = long_trajtr/2023-03-18-12-47-05 (midday,
    // 1385 frames). Same adapter and conventions as av1-av6.
    samples.push_back({
        "uavvisloc_av7", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av7/drone", "av7", 1205,
        "Datasets/UAV_VisLoc_dataset/av7/av7.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av7.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    samples.push_back({
        "uavvisloc_av8", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av8/drone", "av8", 1385,
        "Datasets/UAV_VisLoc_dataset/av8/av8.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av8.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });
    // Heading-tracked variants (2026-11-26, INVESTIGATION_LOG "AerialVL Heading Sign Sweep" + pre-registration):
    // same images and video cache as the base sequence, but Phi1 from the camera-only VO turns
    // (scripts/prepare_aerialvl.py heading-track) instead of the constant 90. Separate sample names so no baseline
    // output is overwritten; "uavvisloc_av2" as a filter does not match them.
    samples.push_back({
        "uavvisloc_hdg_av2", "uavvisloc",
        "Datasets/UAV_VisLoc_dataset/av2/drone", "av2", 498,
        "Datasets/UAV_VisLoc_dataset/hdg_av2/hdg_av2.csv",
        "Images/map_clean_aerialvl_large.png",
        "Datasets/aerialvl_coordinates_range.csv",
        "aerialvl_large",
        "Videos/dataset_uavvisloc_av2.avi",
        /*consensus_half_m=*/870.0, /*has_compass=*/false,
    });

    return samples;
}
