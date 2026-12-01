include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

# Shared helpers (procedural textures, temp dirs) live in test_helpers.hpp.
function(dronenav_add_test name label)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE DroneNavigation GTest::gtest_main)
    target_compile_options(${name} PRIVATE -Wall -Wextra)
    target_compile_definitions(${name} PRIVATE
        DRONENAV_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
        DRONENAV_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    if(DRONENAV_ENABLE_ONNX)
        target_link_libraries(${name} PRIVATE onnxruntime)
        set_target_properties(${name} PROPERTIES BUILD_RPATH ${onnxruntime_dist_SOURCE_DIR}/lib)
    endif()
    gtest_discover_tests(${name} PROPERTIES LABELS ${label} DISCOVERY_TIMEOUT 60)
endfunction()

dronenav_add_test(test_unit unit
    test_camera_model.cpp
    test_coordinate_utils.cpp
    test_reference_grid.cpp
    test_telemetry_importer.cpp
    test_vlad.cpp
    test_prewarp.cpp
    test_kalman.cpp
    test_vo_kalman.cpp
    test_stills_vo.cpp
    test_thread_pool.cpp
    test_navigation_view.cpp
    test_gt_exclusions.cpp)

dronenav_add_test(test_integration integration
    test_split_pipeline.cpp)

if(DRONENAV_ENABLE_ONNX)
    dronenav_add_test(test_local_only local_only
        test_matcher_cache.cpp)
endif()

# Command-line contract of Main (2026-11-29). A missing or misspelt algorithm used to fall through to HYBRID (the
# estimator never to default to) and still run -- a silent different experiment. The misspelt case uses location "d" with
# a filter matching no sample, so even the old behaviour exits quickly without network access; the regex distinguishes
# the new error ("'.") from the old "', using HYBRID." message.
# (Mutation-testing caveat: the old NO-argument behaviour runs j+m+h, which fetches Google Maps if config.ini exists.)
add_test(NAME main_cli_requires_algorithm COMMAND Main)
set_tests_properties(main_cli_requires_algorithm PROPERTIES LABELS unit PASS_REGULAR_EXPRESSION "Usage: ")
add_test(NAME main_cli_rejects_unknown_algorithm COMMAND Main orbb d no_such_sample)
set_tests_properties(main_cli_rejects_unknown_algorithm PROPERTIES LABELS unit
    PASS_REGULAR_EXPRESSION "Unknown algorithm 'orbb'\\.")
add_test(NAME main_switch_list_complete
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR}/src -P ${CMAKE_CURRENT_SOURCE_DIR}/check_switch_list.cmake)
set_tests_properties(main_switch_list_complete PROPERTIES LABELS unit)

# Python twin of test_gt_exclusions.cpp (2026-12-01): the scoring scripts and the C++ side must read the same
# exclusion table. Stdlib only; registered only where a Python 3 interpreter exists (the CI container may lack one).
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME python_gt_exclusions
        COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/test_gt_exclusions.py)
    set_tests_properties(python_gt_exclusions PROPERTIES LABELS unit)
endif()
