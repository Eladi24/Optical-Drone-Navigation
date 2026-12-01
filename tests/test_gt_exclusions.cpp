// Ground-truth exclusion table (data/ground_truth_exclusions.csv). Regression for a silent scoring split (2026-12-01):
// flight 06's frames 92-183 carry GPS labels 6 stills behind the images (dataset defect, found 2026-11-29). Python
// scoring excluded them, but the C++ side (live truth panel, R@k telemetry columns, end-of-run error graph) still
// scored against the wrong labels. Both sides now read one tracked table.
#include "GroundTruthAnnotator.hpp"
#include "test_helpers.hpp"
#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {
void writeFile(const std::string& path, const std::string& text)
{
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream f(path);
    f << text;
}

const char* kHeader = "# comment line\nsample,first_frame,last_frame,reason\n";

// Dense ground truth for frames 0..n-1, every label non-zero.
void writeDenseGroundTruth(const std::string& sample, int n)
{
    std::string text = "Frame,Time_Sec,Lat,Lng,Label\n";
    for (int k = 0; k < n; ++k)
        text += std::to_string(k) + "," + std::to_string(k * 3) + ",30." + std::to_string(100 + k) + ",120.5,img_" +
                std::to_string(k + 1) + ".JPG\n";
    writeFile("CSV Files/ground_truth_" + sample + ".csv", text);
}
}  // namespace

TEST(GroundTruthExclusions, ExcludedSpanBecomesUnlabelledInclusive)
{
    testutil::ScopedTempCwd tmp;
    writeDenseGroundTruth("uavvisloc_06", 10);
    writeFile("data/ground_truth_exclusions.csv",
              std::string(kHeader) + "uavvisloc_06,3,5,labels lag, with a comma\nuavvisloc_01,0,9,other flight\n");

    auto path = loadGroundTruthPath("uavvisloc_06");
    ASSERT_EQ(path.size(), 10u);
    for (int k = 0; k < 10; ++k) {
        const bool excluded = (k >= 3 && k <= 5);
        EXPECT_EQ(path[k].first == 0.0, excluded) << "frame " << k;
    }

    auto spans = loadGroundTruthExclusions("uavvisloc_06", "data/ground_truth_exclusions.csv");
    ASSERT_EQ(spans.size(), 1u);
    EXPECT_EQ(spans[0].reason, "labels lag, with a comma");
}

TEST(GroundTruthExclusions, OtherSamplesUntouched)
{
    testutil::ScopedTempCwd tmp;
    writeDenseGroundTruth("uavvisloc_03", 6);
    writeFile("data/ground_truth_exclusions.csv", std::string(kHeader) + "uavvisloc_06,0,5,x\n");
    auto path = loadGroundTruthPath("uavvisloc_03");
    ASSERT_EQ(path.size(), 6u);
    for (const auto& p : path) EXPECT_NE(p.first, 0.0);
}

TEST(GroundTruthExclusions, MalformedRowThrows)
{
    testutil::ScopedTempCwd tmp;
    writeFile("bad.csv", std::string(kHeader) + "uavvisloc_06,92,abc,x\n");
    EXPECT_THROW(loadGroundTruthExclusions("uavvisloc_06", "bad.csv"), std::runtime_error);
    writeFile("reversed.csv", std::string(kHeader) + "uavvisloc_06,183,92,x\n");
    EXPECT_THROW(loadGroundTruthExclusions("uavvisloc_06", "reversed.csv"), std::runtime_error);
    writeFile("noheader.csv", "uavvisloc_06,92,183,x\n");
    EXPECT_THROW(loadGroundTruthExclusions("uavvisloc_06", "noheader.csv"), std::runtime_error);
}

TEST(GroundTruthExclusions, MissingTableExcludesNothing)
{
    testutil::ScopedTempCwd tmp;
    EXPECT_TRUE(loadGroundTruthExclusions("uavvisloc_06", "no_such_table.csv").empty());
}

// The tracked table itself must parse with the C++ reader and still hold flight 06's span (the Python twin
// checks the same file in tests/test_gt_exclusions.py).
TEST(GroundTruthExclusions, TrackedTableHoldsFlight06)
{
    const std::string table = std::string(DRONENAV_SOURCE_DIR) + "/data/ground_truth_exclusions.csv";
    auto spans = loadGroundTruthExclusions("uavvisloc_06", table);
    ASSERT_EQ(spans.size(), 1u);
    EXPECT_EQ(spans[0].first_frame, 92);
    EXPECT_EQ(spans[0].last_frame, 183);
}
