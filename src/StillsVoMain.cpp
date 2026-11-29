// StillsVO: the C++ stills visual odometry over a whole flight, written in the Python CSV schema (2026-11-29).
//
//   ./build/StillsVO <flight> [--input jpeg|video]
//     <flight>       UAV-VisLoc-format flight folder name under Datasets/UAV_VisLoc_dataset (01, av2, ...)
//     --input jpeg   (default) the original JPEGs, decoded like the Python reference (IMREAD_REDUCED_GRAYSCALE_4)
//                    -> CSV Files/stills_vo_cpp_uavvisloc_<flight>.csv        (port-fidelity check, Stage A)
//     --input video  the frames the live loop sees (Videos/dataset_uavvisloc_<flight>.avi, MJPG, resized to 1/4;
//                    assembled first, as Main does, when the cache is missing)
//                    -> CSV Files/stills_vo_cppvideo_uavvisloc_<flight>.csv   (input-domain check, Stage B)
//
// Pre-registered acceptance (INVESTIGATION_LOG "Stills VO C++ Port", committed before the first run), design flights
// only (01 03 04 08 10 av1 av2), frozen KF-VO, scored by scripts/vo_port_check.py:
//   Stage A (jpeg vs the Python CSV): per flight ok-flag agreement >= 97% of pairs; median |delta disp| <= 2 full-res px
//   on pairs ok in both; KF-VO combined mean and median each within +-2 m of KF-VO on the Python VO (both with the
//   causal pre-first-ok rule). Fail -> diagnose, no Stage B.
//   Stage B (video vs Stage A): the same three criteria. Fail -> the live loop reads the original JPEG by path.
#include "DatasetVideoAssembler.hpp"
#include "StillsVisualOdometry.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <flight> [--input jpeg|video]" << std::endl;
        return 2;
    }
    const std::string fl = argv[1];
    std::string input = "jpeg";
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--input" && i + 1 < argc) input = argv[++i];
        else { std::cerr << "unknown argument '" << a << "'" << std::endl; return 2; }
    }
    if (input != "jpeg" && input != "video") { std::cerr << "--input must be jpeg or video" << std::endl; return 2; }
    try {
        const std::string dir = "Datasets/UAV_VisLoc_dataset/" + fl;
        const std::vector<StillRecord> rows =
            loadStillSensorTrack(dir + "/" + fl + ".csv", "CSV Files/agl_uavvisloc_" + fl + ".csv");
        cv::VideoCapture cap;
        int full_w = 0, full_h = 0, next_video_idx = 0;
        if (input == "jpeg") {
            const cv::Mat first = cv::imread(dir + "/drone/" + rows.front().filename, cv::IMREAD_GRAYSCALE);
            if (first.empty()) throw std::runtime_error("cannot read " + rows.front().filename);
            full_w = first.cols; full_h = first.rows;
        } else {
            const std::string vid = "Videos/dataset_uavvisloc_" + fl + ".avi";
            // Missing cache -> assemble it exactly as Main does (same function, same frames the live loop decodes).
            if (!std::filesystem::exists(vid) &&
                !assembleDatasetVideo(dir + "/drone", fl, static_cast<int>(rows.size()), vid))
                throw std::runtime_error("could not assemble " + vid);
            if (!cap.open(vid)) throw std::runtime_error("cannot open " + vid + " (run Main once to assemble it)");
            full_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
            full_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        }
        auto reduced = [&](const StillRecord& r) {
            if (input == "jpeg") return stillsvo::readReducedJpeg(dir + "/drone/" + r.filename);
            if (r.video_idx != next_video_idx) {   // rows are normally consecutive; seek only if not
                cap.set(cv::CAP_PROP_POS_FRAMES, r.video_idx);
                next_video_idx = r.video_idx;
            }
            cv::Mat frame;
            if (!cap.read(frame)) throw std::runtime_error("video ends before frame " + std::to_string(r.video_idx));
            ++next_video_idx;
            return stillsvo::reduceFrame(frame);
        };
        const std::string out = "CSV Files/stills_vo_" + std::string(input == "jpeg" ? "cpp" : "cppvideo") +
                                "_uavvisloc_" + fl + ".csv";
        VoPairCsvWriter w(out, full_w, full_h);
        VoFeatureExtractor ex;
        VoFeatures prev = ex.extract(reduced(rows.front()), full_w);
        int ok = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t k = 1; k < rows.size(); ++k) {
            VoFeatures cur = ex.extract(reduced(rows[k]), full_w);
            const VoPair p = registerVoPair(prev, cur);
            w.write(rows[k - 1].num, rows[k].num, p);
            ok += p.ok;
            prev = std::move(cur);
            if (k % 100 == 0) std::cout << "[" << fl << "] " << k << "/" << rows.size() << std::endl;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "[" << fl << "] done (" << input << "): " << ok << "/" << rows.size() - 1 << " pairs ok -> " << out
                  << "  (" << 1000.0 * s / (rows.size() - 1) << " ms/pair)" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "StillsVO: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
