# neo2p: offline processing of two-photon calcium imaging recordings.
# Copyright (C) 2026 rysk-t. SPDX-License-Identifier: GPL-3.0-only (LICENSE; third parties: NOTICE.md).

# neo2p: two-photon offline processing . The recordings read (.dat + Config, TIFF), their motion
# correction, the alignment to another day, projections, ROI traces and the TIFF export: what neo2p-view does to a
# recording, without a window and without the acquisition (no DAQ, ZeroMQ or ImGui). Its own repository (rysk-t/neo2p);
# it builds by itself or as a subproject.
cmake_minimum_required(VERSION 3.20)
# macOS 14 and later (13 need not be supported): Accelerate's new LAPACK and BLAS interfaces
# (ACCELERATE_NEW_LAPACK, macOS 13.3 and later), and neo2p-view.app's LSMinimumSystemVersion (mac/Info.plist.in). Set
# before project() (where APPLE is not known yet; ignored elsewhere).
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "The oldest macOS the programs run on")
# The release's version: in the windows' title, neo2p --version and the app's Info.plist as
# v<VERSION> (<commit>). Raise it for each release, before its tag vX.Y.Z (the release workflow checks the two agree).
project(neo2p VERSION 0.9.7 LANGUAGES CXX)

option(NEO2P_ENABLE_DEEPCAD "Build the experimental standalone DeepCAD-RT training/inference tool" OFF)
option(NEO2P_PUBLIC_BUILD "Disable laboratory-only DeepCAD execution in the public build" OFF)
if(NEO2P_PUBLIC_BUILD AND NEO2P_ENABLE_DEEPCAD)
  message(FATAL_ERROR "DeepCAD-RT is available only in laboratory builds")
endif()

if(PROJECT_IS_TOP_LEVEL)  # built by itself: what a parent project's top level sets otherwise
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  if(MSVC)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
      add_compile_options(/utf-8)  # the sources are UTF-8 (cl reads them in the system code page otherwise)
    endif()
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")  # static CRT: one exe to copy
  endif()
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(NEO2P_ENABLE_DEEPCAD)
  # The Windows CUDA SDK is compiled with MSVC and the shared CRT. Keep it in a
  # separate build/process from the normal icx + static-MKL tool.
  if(NOT WIN32 OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR "DeepCAD-RT currently requires a separate Windows MSVC Release build")
  endif()
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()
if(NOT TARGET nlohmann_json::nlohmann_json)
  include(FetchContent)
  FetchContent_Declare(json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(json)
endif()

add_library(neo2p STATIC
  src/scan_correct.cpp        # experimental scan phase and bandwidth calibration
  src/scan_estimate.cpp       # --scan-estimate, diagnostics only
  src/deepcad_process.cpp     # native subprocess bridge (no LibTorch)
  src/preprocess.cpp          # opt-in float scan, motion, filters and diagnostics
  src/preprocess_preview.cpp  # bounded advanced preprocessing preview and settings
  src/shot_noise.cpp          # raw-coordinate shot-noise estimation and GAT
  src/raw_extract.cpp         # opt-in ROI weights on pre-registration pixels
  src/denoise_llr.cpp        # experimental spatial Wiener and SW-LLR
  src/denoise_cli.cpp        # --denoise-test, independent from the pipeline
  src/motion_correct.cpp      # block phase correlation (the window, Z-stack steps before averaging)
  src/motion_pooling.cpp      # bounded sparse correlation pooling
  src/plain_tiff.cpp          # uint16 / int16 ImageJ hyperstacks
  src/tile_register.cpp       # tiles put together by their overlaps
  src/view_process.cpp        # the motion table, the alignment table, the 3D filters
  src/recording.cpp           # a recording's files mapped, its axes
  src/nd2.cpp                 # Nikon ND2 files (version 3, uncompressed)
  src/dcimg.cpp               # Hamamatsu DCIMG files (16-bit, one session)
  src/storage_kind.cpp        # what a file is stored on (SSD, HDD, network)
  src/local_cache.cpp         # a file server's recordings read from a copy on this PC (~/.neo2p/local_cache.json)
  src/mosaic.cpp              # a tiling's tiles on one canvas
  src/recording_process.cpp   # projections, summary images, ROI traces, the TIFF export
  src/pipeline.cpp            # the one-read pipeline (neo2p --run)
  src/run_artifacts.cpp       # shared File selection from immutable result provenance
  src/simd_avx2.cpp
  src/day_align.cpp           # the alignment to another day (rotation, affine, blocks)
  src/linalg.cpp              # the denoise's linear algebra without MKL / Accelerate
  src/session.cpp             # recordings joined into a session (--run --join / --depth)
  src/recording_read.cpp      # a recording's description and frames as files (--info, --frames), spikes from traces (--deconvolve)
  src/detect.cpp              # cell detection (suite2p's sparsery, roi_stats)
  src/extract.cpp             # masks, traces, baseline, OASIS, the classifier
  src/cells.cpp               # stage 3 from the ROIs to the files
  src/stat_io.cpp             # stat.npy (pickled) and stat.json
  src/pickle_tree.cpp         # a pickle read into a tree and written back (suite2p's stat.npy and ops.npy)
  src/suite2p_project.cpp     # a suite2p project opened as a result, edited and given back
  src/npy_path.cpp            # shared final-leaf native paths for NPY I/O
  src/cell_size.cpp           # the cells' size from a mean image (Auto)
  src/s2p_shared.cpp          # what neo2p --run and the window's extraction share (enhanced mean, presets, bin size)
  src/detection_history.cpp
  src/commands.cpp            # --export / --align / --roi / --run
  # What the window (neo2p-view, gui/) needs besides, without a window of its own: from the earlier viewer.
  src/error_log.cpp           # the log and settings folder (~/.neo2p)
  src/display.cpp             # a frame made into the picture shown (ranges, colours, colormaps)
  src/recording_cache.cpp     # what is kept in _cached: least values, projections
  src/roi_traces.cpp          # the ROIs' traces on a thread, the ROIs and traces kept
  src/movie.cpp               # the movie of every path (AVI, RGB or 16-bit TIFF)
  src/avi_writer.cpp          # Motion-JPEG AVI (the JPEG: the Windows Imaging Component; ImageIO on macOS)
  src/s2p_run.cpp             # the extraction as the window runs it (a Source of frames; the results read, ROIs added)
  src/s2p_opt.cpp             # shared detection parameter search
  src/lccd.cpp                # block-wise soma detection and Suite2p supplementation
  src/soma.cpp                # soma-first detector (anatomy + coherent low-SNR activity)
  src/soma_features.cpp       # features on time bins for the built-in neoSoma classifier
  src/soma_search.cpp         # pooled activity, ring recovery and radial dark somata
  src/soma_scales.cpp         # supplemental masks at neighbouring soma diameters
  src/soma_rings.cpp
  src/soma_radial.cpp
  src/soma_contours.cpp
  src/roi_refine.cpp          # Magic wand refinement for both neoSoma detectors
  src/soma_block_max.cpp
  src/soma_covariance.cpp
  src/soma_motion.cpp
  src/s2p_post.cpp            # the post-process table (signal, baseline, smoothing, scale)
  src/roi_cluster.cpp         # Post-process's Cluster map: k-means and Rastermap-style order of the ROIs' traces
  src/roi_wand.cpp            # polar-coordinate dynamic-programming Cell Magic Wand contour finder
  src/s2p_view.cpp            # a recording (or a session) as the extraction window takes it
  src/post_run.cpp            # select a current or archived extraction for Post-process
  src/s2p_headless.cpp)       # the results read, the post-process table written, --post-run / --curate
target_include_directories(neo2p PUBLIC src)
# neoSoma CNN 1.0 Light and Max are self-contained, including in archives and wheels. Generate only on model changes.
set(_cnn_weights "${CMAKE_CURRENT_BINARY_DIR}/generated/neo2p_cnn_weights.inc")
add_custom_command(OUTPUT "${_cnn_weights}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/res/neosoma_cnn.bin"
          "-DCONSTANTS=${CMAKE_CURRENT_SOURCE_DIR}/src/cnn/fit.h" "-DOUTPUT=${_cnn_weights}"
          "-DMODEL=neoSoma CNN 1.0 Light" -DKEY=sha256
          -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_cnn.cmake"
  DEPENDS tools/embed_cnn.cmake res/neosoma_cnn.bin src/cnn/fit.h
  VERBATIM)
set(_max_weights "${CMAKE_CURRENT_BINARY_DIR}/generated/neo2p_max_weights.inc")
add_custom_command(OUTPUT "${_max_weights}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/res/neosoma_cnn_max.bin"
          "-DCONSTANTS=${CMAKE_CURRENT_SOURCE_DIR}/src/cnn/residual.h" "-DOUTPUT=${_max_weights}"
          "-DMODEL=neoSoma CNN 1.0 Max" -DKEY=weightsSha256
          -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_cnn.cmake"
  DEPENDS tools/embed_cnn.cmake res/neosoma_cnn_max.bin src/cnn/residual.h
  VERBATIM)
# Max 1.0N (Max 1.0's network, other weights) and Max 1.1ribo-beta (another network, tools/convert_max11_weights.py).
set(_max_n_weights "${CMAKE_CURRENT_BINARY_DIR}/generated/neo2p_max_n_weights.inc")
add_custom_command(OUTPUT "${_max_n_weights}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/res/neosoma_cnn_max_n.bin"
          "-DCONSTANTS=${CMAKE_CURRENT_SOURCE_DIR}/src/cnn/residual.h" "-DOUTPUT=${_max_n_weights}"
          "-DMODEL=neoSoma CNN Max 1.0N" -DKEY=weightsSha256N
          -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_cnn.cmake"
  DEPENDS tools/embed_cnn.cmake res/neosoma_cnn_max_n.bin src/cnn/residual.h
  VERBATIM)
set(_max11_weights "${CMAKE_CURRENT_BINARY_DIR}/generated/neo2p_max11_weights.inc")
add_custom_command(OUTPUT "${_max11_weights}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/res/neosoma_cnn_max11_ribo_beta.bin"
          "-DCONSTANTS=${CMAKE_CURRENT_SOURCE_DIR}/src/cnn/max11.h" "-DOUTPUT=${_max11_weights}"
          "-DMODEL=neoSoma CNN Max 1.1ribo-beta" -DKEY=weightsSha256
          -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_cnn.cmake"
  DEPENDS tools/embed_cnn.cmake res/neosoma_cnn_max11_ribo_beta.bin src/cnn/max11.h
  VERBATIM)
target_sources(neo2p PRIVATE "${_max_n_weights}" "${_max11_weights}"
  src/cnn/max11_model.cpp src/cnn/max11_features.cpp src/cnn/max11_network.cpp src/cnn/max11_detect.cpp)
target_sources(neo2p PRIVATE "${_cnn_weights}" "${_max_weights}" src/cnn/model.cpp src/cnn/project.cpp
  src/cnn/cpu.cpp src/cnn/network.cpp src/cnn/select.cpp src/cnn/classifier.cpp
  src/cnn/opencl.cpp src/cnn/scale.cpp src/cnn/match.cpp src/cnn/detector.cpp
  src/cnn/residual_model.cpp src/cnn/residual_weights.cpp src/cnn/residual_scalar.cpp src/cnn/residual_features.cpp
  src/cnn/residual_activity.cpp src/cnn/residual_match.cpp src/cnn/residual_network.cpp src/cnn/residual_decode.cpp)
# Cellpose-SAM run natively from the official weights file, which is not part of neo2p (src/cellpose/store.h gets it
# on first use). masks.cpp and model.cpp follow the order of the reference's float32 operations.
target_sources(neo2p PRIVATE src/cellpose/model.cpp src/cellpose/network.cpp src/cellpose/masks.cpp
  src/cellpose/opencl.cpp src/cellpose/store.cpp src/cellpose/detector.cpp)
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  set_property(SOURCE src/cellpose/masks.cpp src/cellpose/model.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:precise)
elseif(NOT MSVC)
  set_property(SOURCE src/cellpose/masks.cpp src/cellpose/model.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
option(NEO2P_ENABLE_OPENCL "Allow the neoSoma CNN detectors to use an installed OpenCL GPU" ON)
if(NEO2P_ENABLE_OPENCL)
  target_link_libraries(neo2p PRIVATE ${CMAKE_DL_LIBS})
else()
  target_compile_definitions(neo2p PRIVATE NEO2P_DISABLE_OPENCL)
endif()
target_include_directories(neo2p PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
# Local contrast divides the difference of nearby intensities by a local
# deviation. Reassociation can move nearly tied peaks by a pixel.
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  set_property(SOURCE src/cnn/project.cpp src/cnn/residual_model.cpp src/cnn/residual_scalar.cpp
               src/cnn/residual_network.cpp src/cnn/residual_decode.cpp
               APPEND PROPERTY COMPILE_OPTIONS /fp:precise)
  # The Max projections and smoothing require separately rounded operations.
  # Keep the explicit std::fma calls in the elementary functions.
  # The CNN tests instantiate the same reduction templates as the projections.
  # The diameter matching (match.cpp, residual_match.cpp) resamples bins, and masks of Max, in the order of its
  # Python reference.
  set_property(SOURCE src/cnn/residual_features.cpp src/cnn/residual_activity.cpp src/cnn/test.cpp
               src/cnn/match.cpp src/cnn/residual_match.cpp
               src/cnn/max11_features.cpp src/cnn/max11_network.cpp src/cnn/max11_detect.cpp
               APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
elseif(NOT MSVC)
  set_property(SOURCE src/cnn/residual_features.cpp src/cnn/residual_activity.cpp src/cnn/test.cpp
               src/cnn/match.cpp src/cnn/residual_match.cpp
               src/cnn/max11_features.cpp src/cnn/max11_network.cpp src/cnn/max11_detect.cpp
               APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
if(NEO2P_PUBLIC_BUILD)
  target_compile_definitions(neo2p PUBLIC NEO2P_PUBLIC_BUILD=1)
endif()
# suite2p's default cell classifier (res/suite2p_classifier.json: its classifiers/classifier.npy converted by
# tools/suite2p_classifier.py; GPL-3.0 as neo2p, NOTICE.md), in the programs: used when no neo2p_classifier.json is found
# . Its bytes in a header, written when CMake runs (made again when the file changes).
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/res/suite2p_classifier.json)
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/res/suite2p_classifier.json _neo2p_cls HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _neo2p_cls "${_neo2p_cls}")
string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" _neo2p_cls "${_neo2p_cls}")
file(WRITE ${CMAKE_BINARY_DIR}/generated/neo2p_suite2p_classifier.h
  "// res/suite2p_classifier.json (made by CMakeLists.txt)\n#pragma once\nstatic const unsigned char kSuite2pClassifierJson[] = {\n${_neo2p_cls}};\n")
target_include_directories(neo2p PRIVATE ${CMAKE_BINARY_DIR}/generated)
if(WIN32)
  target_link_libraries(neo2p PUBLIC windowscodecs ole32 oleaut32 advapi32 winhttp)  # winhttp: src/cellpose/store.cpp
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
    # WinLibs GCC 16 emits aligned 256-bit stores to 16-byte stack slots
    # when copying worker captures or an inlined ROI sort comparator.
    # Limit aggregate moves to ABI alignment.
    set_property(SOURCE src/movie.cpp src/recording_process.cpp src/roi_quality_test.cpp
                 APPEND PROPERTY COMPILE_OPTIONS -mmove-max=128)
  endif()
endif()
target_link_libraries(neo2p PUBLIC nlohmann_json::nlohmann_json)

# macOS (2026-11-10): the Win32 calls the sources make (file mappings, temporary files, the exe's folder) and the Windows
# CRT names, over POSIX (mac/compat, mac/win_file_compat.cpp; force-included win_crt_compat.h). No MKL there: the PCA
# denoise over Accelerate, and the motion correction's FFTs on Accelerate's vDSP (2026-11-28: NEO2P_HAVE_VDSP,
# motion_correct.cpp). On an Apple M5 and an ND2 of
# 5424 frames of 512 x 512 the motion took 2.3 s with vDSP and 15 s with our own FFT, the shifts the same to 0.01 px;
# -DNEO2P_MAC_VDSP=OFF builds with our own FFT (as the MinGW build) to compare. The AVI's JPEG is ImageIO's (avi_writer.cpp).
if(APPLE)
  target_sources(neo2p PRIVATE mac/win_file_compat.cpp)
  target_include_directories(neo2p BEFORE PUBLIC mac/compat)
  target_compile_options(neo2p PUBLIC -include ${CMAKE_CURRENT_SOURCE_DIR}/mac/compat/win_crt_compat.h)
  target_compile_definitions(neo2p PUBLIC NEO2P_ACCELERATE=1)
  target_link_libraries(neo2p PUBLIC "-framework Accelerate" "-framework ImageIO" "-framework CoreGraphics" "-framework CoreFoundation")
  option(NEO2P_MAC_VDSP "macOS: the motion correction's FFTs on Accelerate's vDSP" ON)
  if(NEO2P_MAC_VDSP)
    target_compile_definitions(neo2p PUBLIC NEO2P_HAVE_VDSP=1)
  endif()
endif()

# Intel MKL from oneAPI (the motion correction's FFT, the denoise's BLAS / LAPACK), linked statically so the exe runs
# as is on the offline acquisition PC; MSVC-ABI toolchains only (icx). Optional: without it (-DNEO2P_USE_INTEL_LIBS=OFF,
# MinGW) the FFT and the denoise's linear algebra are our own (motion_correct.cpp, linalg.cpp), which a GPL release can be
# built with (macOS: Accelerate's, above). IPP was linked too until 2026-11-14 but no source called it.
option(NEO2P_USE_INTEL_LIBS "Use Intel MKL when found (icx / MSVC builds)" ON)
if(NEO2P_USE_INTEL_LIBS AND MSVC)
  set(MKL_LINK static)
  set(MKL_THREADING sequential)
  set(MKL_INTERFACE lp64)
  find_package(MKL CONFIG QUIET HINTS "$ENV{MKLROOT}/lib/cmake/mkl")
  if(MKL_FOUND)
    target_link_libraries(neo2p PUBLIC MKL::MKL)
    target_compile_definitions(neo2p PUBLIC NEO2P_HAVE_MKL)
  endif()
  message(STATUS "neo2p: Intel MKL ${MKL_FOUND}")
endif()

# The release requires AVX2 and FMA on x86-64 (2026-11-29). icx's /QaxCORE-AVX2 chose the baseline on AMD CPUs;
# /arch:AVX2 uses the instructions on either vendor. Fused multiply-adds can change the rounding of results.
# The Intel Macs supported by macOS 14 have AVX2; in a universal build only the x86_64 slice gets these flags.
option(NEO2P_REQUIRE_AVX2 "Require AVX2 and FMA on x86-64" ON)
set(NEO2P_X86_64 OFF)
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
  if("x86_64" IN_LIST CMAKE_OSX_ARCHITECTURES)
    set(NEO2P_X86_64 ON)
  endif()
elseif(CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
  if(CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x86_64|AMD64|amd64|x64|X64)$")
    set(NEO2P_X86_64 ON)
  endif()
elseif(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
  set(NEO2P_X86_64 ON)
endif()

if(NEO2P_X86_64 AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  set_source_files_properties(src/simd_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()

if(NOT NEO2P_REQUIRE_AVX2)
  target_compile_definitions(neo2p PRIVATE NEO2P_BASELINE_FFT)
endif()

# MinGW GCC spills AVX registers with aligned moves although the Win64 ABI aligns the stack to 16 bytes only (GCC bug
# 54412): a crash that depends on the caller. The assembler (binutils 2.38+) writes them as unaligned moves instead.
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-Wa,-muse-unaligned-vector-move" NEO2P_UNALIGNED_MOVES)
endif()

function(neo2p_avx2 target)
  if(NEO2P_REQUIRE_AVX2 AND NEO2P_X86_64)
    if(APPLE)
      target_compile_options(${target} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:SHELL:-Xarch_x86_64 -mavx2>"
        "$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:SHELL:-Xarch_x86_64 -mfma>")
    elseif(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "^(MSVC|IntelLLVM)$")
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>")
    elseif(MSVC)  # clang-cl
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/clang:-mavx2;/clang:-mfma>")
    else()
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-mavx2;-mfma>")
      if(NEO2P_UNALIGNED_MOVES)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wa,-muse-unaligned-vector-move>")
      endif()
    endif()
  endif()
  if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(${target} PRIVATE "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O3>")
  endif()
endfunction()
neo2p_avx2(neo2p)

# On Windows, the loader calls this baseline entry point before either CRT startup (which runs C++
# static initializers) or the application's main. Compile it separately, without AVX, LTO or a stack
# security cookie check: the CRT has not yet initialized its cookie. It uses only Win32 APIs.
function(neo2p_cpu_guard target gui)
  if(WIN32 AND NEO2P_REQUIRE_AVX2 AND NEO2P_X86_64)
    set(guard ${target}_cpu_guard)
    add_library(${guard} OBJECT src/cpu_guard.cpp)
    set_target_properties(${guard} PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
    if(gui)
      target_compile_definitions(${guard} PRIVATE NEO2P_CPU_GUARD_GUI)
      target_link_libraries(${target} PRIVATE user32)
    endif()
    if(MSVC)
      target_compile_options(${guard} PRIVATE /GS-)
      if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        target_compile_options(${guard} PRIVATE /arch:SSE2 /GL- /JMC-)
      else()  # icx or clang-cl
        target_compile_options(${guard} PRIVATE /clang:-mno-avx /clang:-mno-avx2 /clang:-mno-fma /clang:-mxsave /clang:-fno-lto)
      endif()
      target_link_options(${target} PRIVATE "LINKER:/ENTRY:neo2pCpuGuardEntry")
    else()  # MinGW-w64
      target_compile_options(${guard} PRIVATE -mno-avx -mno-avx2 -mno-fma -fno-lto -fno-stack-protector)
      target_link_options(${target} PRIVATE -Wl,--entry,neo2pCpuGuardEntry)
    endif()
    target_sources(${target} PRIVATE $<TARGET_OBJECTS:${guard}>)
    target_link_libraries(${target} PRIVATE kernel32)
  endif()
endfunction()

# The build in the windows' title, the log, beside the camera button (app_version.h) and in neo2p --version: the
# release's version (project() above) and the commit's hash, read when CMake configures (configure again after a commit
# to refresh it), "-dirty" with uncommitted changes (the commit's day before); and a note of how it was built: "own build" unless the download's scripts made it
# (tools/package_*: NEO2P_DIST_BUILD, which build.bat / build.sh pass with "dist"), and "MKL" with Intel MKL in it (not
# to be given away: NOTICE.md), "internal, MKL" when the scripts made it so. The note says how; it proves nothing (anyone
# can pass the option): the release notes' SHA-256 do.
option(NEO2P_DIST_BUILD "Built by the download's scripts (tools/package_*); else the version says own build" OFF)
set(NEO2P_VIEW_VERSION "v${PROJECT_VERSION}")
set(NEO2P_VIEW_COMMIT "unknown")
set(NEO2P_VIEW_DIRTY 0)
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_CURRENT_SOURCE_DIR} log -1 --format=%h
    OUTPUT_VARIABLE _neo2p_log OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _neo2p_git)
  if(_neo2p_git EQUAL 0 AND _neo2p_log MATCHES "^([0-9a-f]+)$")
    set(NEO2P_VIEW_COMMIT "${CMAKE_MATCH_1}")
    execute_process(COMMAND ${GIT_EXECUTABLE} -C ${CMAKE_CURRENT_SOURCE_DIR} status --porcelain
      OUTPUT_VARIABLE _neo2p_status OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(_neo2p_status)
      set(NEO2P_VIEW_DIRTY 1)
      string(APPEND NEO2P_VIEW_VERSION "-dirty")
    endif()
  endif()
endif()
if(NEO2P_DIST_BUILD AND MKL_FOUND)
  set(NEO2P_BUILD_NOTE "internal, MKL")
elseif(NEO2P_DIST_BUILD)
  set(NEO2P_BUILD_NOTE "")
elseif(MKL_FOUND)
  set(NEO2P_BUILD_NOTE "own build, MKL")
else()
  set(NEO2P_BUILD_NOTE "own build")
endif()
message(STATUS "neo2p: ${NEO2P_VIEW_VERSION} (${NEO2P_VIEW_COMMIT}) [${NEO2P_BUILD_NOTE}]")

# The console tool: neo2p --export / --align / --roi / --run (commands.h). A tiling's tiles go +X, +Y, no scale or rotation.
add_executable(neo2p_tool src/neo2p_main.cpp)
set_source_files_properties(src/neo2p_main.cpp src/s2p_shared.cpp PROPERTIES COMPILE_DEFINITIONS
  "NEO2P_VIEW_VERSION=\"${NEO2P_VIEW_VERSION}\";NEO2P_VIEW_COMMIT=\"${NEO2P_VIEW_COMMIT}\";NEO2P_BUILD_NOTE=\"${NEO2P_BUILD_NOTE}\"")
if(WIN32)  # the icon (res/neo2p.ico)
  enable_language(RC)
  target_sources(neo2p_tool PRIVATE res/neo2p.rc)
endif()
set_target_properties(neo2p_tool PROPERTIES OUTPUT_NAME neo2p RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_tool PRIVATE neo2p)
neo2p_avx2(neo2p_tool)
neo2p_cpu_guard(neo2p_tool OFF)
if(MINGW)
  target_link_options(neo2p_tool PRIVATE -static -municode)
endif()

if(NEO2P_ENABLE_DEEPCAD)
  set(Torch_DIR "" CACHE PATH "LibTorch share/cmake/Torch directory (CUDA Release SDK)")
  get_filename_component(NEO2P_TORCH_ROOT "${Torch_DIR}/../../.." ABSOLUTE)
  # No CUDA source is compiled: only link the SDK's prebuilt import libraries.
  # This also avoids TorchConfig requiring a matching installed nvcc toolkit.
  foreach(lib torch torch_cpu torch_cuda c10 c10_cuda)
    if(NOT EXISTS "${NEO2P_TORCH_ROOT}/lib/${lib}.lib")
      message(FATAL_ERROR "CUDA LibTorch ${lib}.lib not found; set -DTorch_DIR=<libtorch>/share/cmake/Torch")
    endif()
  endforeach()
  add_library(neo2p_deepcad_net STATIC src/deepcad.cpp)
  set_property(TARGET neo2p_deepcad_net PROPERTY CXX_STANDARD 20) # LibTorch 2.14 headers
  target_compile_options(neo2p_deepcad_net PRIVATE /bigobj)
  target_include_directories(neo2p_deepcad_net SYSTEM PRIVATE
    "${NEO2P_TORCH_ROOT}/include" "${NEO2P_TORCH_ROOT}/include/torch/csrc/api/include")
  target_link_libraries(neo2p_deepcad_net PRIVATE nlohmann_json::nlohmann_json
    "${NEO2P_TORCH_ROOT}/lib/torch.lib" "${NEO2P_TORCH_ROOT}/lib/torch_cpu.lib"
    "${NEO2P_TORCH_ROOT}/lib/torch_cuda.lib" "${NEO2P_TORCH_ROOT}/lib/c10.lib"
    "${NEO2P_TORCH_ROOT}/lib/c10_cuda.lib")
  add_executable(neo2p_deepcad src/deepcad_cli.cpp)
  target_link_libraries(neo2p_deepcad PRIVATE neo2p neo2p_deepcad_net)
  target_link_options(neo2p_deepcad PRIVATE /INCLUDE:?warp_size@cuda@at@@YAHXZ)
  set_target_properties(neo2p_deepcad PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  # Runtime DLLs are supplied via PATH, not copied into the normal build folder.
  enable_testing()
  add_test(NAME deepcad_cpu COMMAND "${CMAKE_COMMAND}" -E env "PATH=${NEO2P_TORCH_ROOT}/lib;$ENV{PATH}" $<TARGET_FILE:neo2p_deepcad> --self-test --cpu)
  add_test(NAME deepcad_io_cpu COMMAND "${CMAKE_COMMAND}" -E env "PATH=${NEO2P_TORCH_ROOT}/lib;$ENV{PATH}" $<TARGET_FILE:neo2p_deepcad> --self-test-io)
  # Optional external evaluation fixture: keep the research weights and
  # recording patch out of source control, but make parity a CTest too.
  set(NEO2P_DEEPCAD_GOLDEN_DIR "" CACHE PATH "Directory with model/weights.pt, patch.npy and expected.npy for the CPU FP32 golden test")
  if(NEO2P_DEEPCAD_GOLDEN_DIR)
    foreach(file model/weights.pt patch.npy expected.npy)
      if(NOT EXISTS "${NEO2P_DEEPCAD_GOLDEN_DIR}/${file}")
        message(FATAL_ERROR "DeepCAD golden fixture missing: ${NEO2P_DEEPCAD_GOLDEN_DIR}/${file}")
      endif()
    endforeach()
    add_test(NAME deepcad_golden_cpu COMMAND "${CMAKE_COMMAND}" -E env "PATH=${NEO2P_TORCH_ROOT}/lib;$ENV{PATH}" $<TARGET_FILE:neo2p_deepcad>
      --golden "${NEO2P_DEEPCAD_GOLDEN_DIR}/model/weights.pt" "${NEO2P_DEEPCAD_GOLDEN_DIR}/patch.npy" "${NEO2P_DEEPCAD_GOLDEN_DIR}/expected.npy" --cpu)
  endif()
endif()

# ND2 parsing on files made here (nd2.h): neo2p_nd2_test, no data needed.
add_executable(neo2p_nd2_test src/nd2_test.cpp src/nd2.cpp)
set_target_properties(neo2p_nd2_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_nd2_test PRIVATE nlohmann_json::nlohmann_json)

# DCIMG parsing on files made here (dcimg.h): neo2p_dcimg_test, no data needed.
add_executable(neo2p_dcimg_test src/dcimg_test.cpp src/dcimg.cpp)
set_target_properties(neo2p_dcimg_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# Our own FFT (motion::Fft2 without MKL) against a double reference, and its speed: neo2p_fft_test, no data needed.
add_executable(neo2p_fft_test src/fft_test.cpp)
set_target_properties(neo2p_fft_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_fft_test PRIVATE neo2p)

# The denoise's own linear algebra (linalg.h) against Jacobi's method and MKL, and the denoise's time: neo2p_linalg_test.
add_executable(neo2p_linalg_test src/linalg_test.cpp)
set_target_properties(neo2p_linalg_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_linalg_test PRIVATE neo2p)

# TIFFs made here read back (Recording::openTiff): little- and big-endian, a page per IFD and ImageJ's one IFD past 4 GB,
# the pixels at even and odd bytes: neo2p_tiff_test, no data needed (2026-11-28).
add_executable(neo2p_tiff_test src/tiff_test.cpp)
set_target_properties(neo2p_tiff_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_tiff_test PRIVATE neo2p)

add_executable(neo2p_scan_correct_test src/scan_correct_test.cpp)
set_target_properties(neo2p_scan_correct_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_scan_correct_test PRIVATE neo2p)

add_executable(neo2p_preprocess_test src/preprocess_test.cpp)
add_executable(neo2p_perf_mc_test src/perf_mc_test.cpp)
set_target_properties(neo2p_perf_mc_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_perf_mc_test PRIVATE neo2p)
set_target_properties(neo2p_preprocess_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_preprocess_test PRIVATE neo2p)

add_executable(neo2p_raw_extract_test src/raw_extract_test.cpp)
set_target_properties(neo2p_raw_extract_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_raw_extract_test PRIVATE neo2p)
add_executable(neo2p_denoise_test src/denoise_test.cpp)
set_target_properties(neo2p_denoise_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_denoise_test PRIVATE neo2p)

# The alignment to another day (day_align.h) on made-up images through a known transform: neo2p_day_align_test.
add_executable(neo2p_day_align_test src/day_align_test.cpp)
set_target_properties(neo2p_day_align_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_day_align_test PRIVATE neo2p)

# The 3D filters and projections (view_process.cpp, 2026-10-30) against the earlier code
# kept in view_process_reference.h / view_process_stage1.h: neo2p_view_process_test (Windows: it measures the memory
# with psapi).
if(WIN32)
  add_executable(neo2p_view_process_test src/view_process_test.cpp)
  set_target_properties(neo2p_view_process_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(neo2p_view_process_test PRIVATE neo2p psapi)
endif()

# Local cache settings, copying and eviction on temporary files.
add_executable(neo2p_local_cache_test src/local_cache_test.cpp)
set_target_properties(neo2p_local_cache_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_local_cache_test PRIVATE neo2p)

# ROI measurements, scatter preprocessing and the two classifier routes.
add_executable(neo2p_roi_quality_test src/roi_quality_test.cpp)
set_target_properties(neo2p_roi_quality_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_roi_quality_test PRIVATE neo2p)
add_executable(neo2p_optimize_test src/optimize_test.cpp)
set_target_properties(neo2p_optimize_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_optimize_test PRIVATE neo2p)
add_executable(neo2p_lccd_test src/lccd_test.cpp)
set_target_properties(neo2p_lccd_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_lccd_test PRIVATE neo2p)
add_executable(neo2p_suite2p_project_test src/suite2p_project_test.cpp)
set_target_properties(neo2p_suite2p_project_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_suite2p_project_test PRIVATE neo2p)
add_executable(neo2p_soma_test src/soma_test.cpp)
set_target_properties(neo2p_soma_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_soma_test PRIVATE neo2p)
add_executable(neo2p_cellpose_test src/cellpose/test.cpp)
set_target_properties(neo2p_cellpose_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_cellpose_test PRIVATE neo2p)
add_executable(neo2p_cnn_test src/cnn/test.cpp)
set_target_properties(neo2p_cnn_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_cnn_test PRIVATE neo2p)

# Multi-D feature view's display-only trace calculations, without opening a window.
add_executable(neo2p_scatter_trace_test gui/scatter_trace_test.cpp)
set_target_properties(neo2p_scatter_trace_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_scatter_trace_test PRIVATE neo2p)
# The post-process map windows' planes (All planes, the grid, the tiled PNG), without opening a window.
add_executable(neo2p_plane_grid_test gui/plane_grid_test.cpp)
set_target_properties(neo2p_plane_grid_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
# The extraction window's All planes: which plane's files an edit goes to, the tiles, without opening a window.
add_executable(neo2p_plane_slots_test gui/plane_slots_test.cpp)
set_target_properties(neo2p_plane_slots_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_plane_slots_test PRIVATE neo2p)
add_executable(neo2p_roi_cluster_test src/roi_cluster_test.cpp)
set_target_properties(neo2p_roi_cluster_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_roi_cluster_test PRIVATE neo2p)
add_executable(neo2p_roi_wand_test src/roi_wand_test.cpp)
set_target_properties(neo2p_roi_wand_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(neo2p_roi_wand_test PRIVATE neo2p)

foreach(target neo2p_roi_cluster_test neo2p_roi_wand_test neo2p_nd2_test neo2p_dcimg_test neo2p_fft_test neo2p_linalg_test neo2p_tiff_test neo2p_local_cache_test
               neo2p_day_align_test neo2p_view_process_test neo2p_roi_quality_test neo2p_optimize_test neo2p_lccd_test neo2p_soma_test neo2p_cnn_test neo2p_cellpose_test neo2p_scatter_trace_test neo2p_plane_grid_test neo2p_plane_slots_test neo2p_perf_mc_test
               neo2p_suite2p_project_test)
  if(TARGET ${target})
    neo2p_avx2(${target})
    if(MINGW)
      # Match the shipped executables and avoid loading a different libstdc++ from PATH.
      target_link_options(${target} PRIVATE -static)
    endif()
  endif()
endforeach()

# neo2p-view (2026-11-27): the window, the earlier viewer's brought over (gui/). Dear ImGui and
# ImPlot, fetched at the versions it built with: on Direct3D 11 on Windows, on Metal on macOS (2026-11-28, as its Mac
# build: gui/ui/gui_metal.mm, mac/win_dialogs.mm, mac/volume3d_metal.mm; neo2p-view.app). Elsewhere the console tool and
# the library build without it and without ImGui (-DNEO2P_BUILD_GUI=OFF, the default there).
if(WIN32 OR APPLE)
  set(NEO2P_GUI_DEFAULT ON)
else()
  set(NEO2P_GUI_DEFAULT OFF)
endif()
option(NEO2P_BUILD_GUI "Build neo2p-view, the window (Windows: Dear ImGui on Direct3D 11; macOS: on Metal, an .app)" ${NEO2P_GUI_DEFAULT})
if(NEO2P_BUILD_GUI AND NOT WIN32 AND NOT APPLE)
  message(WARNING "neo2p: neo2p-view is built on Windows and macOS only; NEO2P_BUILD_GUI ignored")
elseif(NEO2P_BUILD_GUI)
  if(APPLE)
    enable_language(OBJC OBJCXX)  # the Cocoa and Metal files (.mm)
  endif()
  include(FetchContent)
  if(NOT TARGET imgui)
    FetchContent_Declare(imgui
      GIT_REPOSITORY https://github.com/ocornut/imgui.git
      GIT_TAG v1.91.9-docking
      GIT_SHALLOW TRUE)
    # ImPlot has no release since v0.16 (2023); this master commit builds against ImGui 1.91.9. It uses ImGui's
    # internals: update the two together. Not shallow: a commit hash cannot be fetched shallowly.
    FetchContent_Declare(implot
      GIT_REPOSITORY https://github.com/epezent/implot.git
      GIT_TAG 851cdbdd60d1dfb64c23e987969694de0f547a6b)
    FetchContent_MakeAvailable(imgui implot)
    if(WIN32)
      add_library(imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_dx11.cpp
        ${implot_SOURCE_DIR}/implot.cpp
        ${implot_SOURCE_DIR}/implot_items.cpp)
    else()  # macOS: AppKit's input, Metal's drawing (the Metal backend with the sampler passed in: mac/imgui)
      add_library(imgui STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_osx.mm
        mac/imgui/imgui_impl_metal_sampler.mm
        ${implot_SOURCE_DIR}/implot.cpp
        ${implot_SOURCE_DIR}/implot_items.cpp)
    endif()
    target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends ${implot_SOURCE_DIR})
  endif()
  # UMAP for the extraction window's scatter plot: umappp (header-only) and the libraries it includes,
  # each at a release (umappp's own list takes their master branches; declared here first, so these are used). Eigen's
  # tests, documentation and BLAS / LAPACK are not built.
  if(NOT TARGET umappp)
    set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_BLAS OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_LAPACK OFF CACHE BOOL "" FORCE)
    set(EIGEN_BUILD_DEMOS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(aarand GIT_REPOSITORY https://github.com/LTLA/aarand GIT_TAG v1.1.0 GIT_SHALLOW TRUE)
    FetchContent_Declare(subpar GIT_REPOSITORY https://github.com/LTLA/subpar GIT_TAG v0.5.2 GIT_SHALLOW TRUE)
    FetchContent_Declare(sanisizer GIT_REPOSITORY https://github.com/LTLA/sanisizer GIT_TAG v0.2.2 GIT_SHALLOW TRUE)
    FetchContent_Declare(knncolle GIT_REPOSITORY https://github.com/knncolle/knncolle GIT_TAG v3.1.2 GIT_SHALLOW TRUE)
    FetchContent_Declare(eigen GIT_REPOSITORY https://gitlab.com/libeigen/eigen GIT_TAG 5.0.0 GIT_SHALLOW TRUE)
    FetchContent_Declare(irlba GIT_REPOSITORY https://github.com/libscran/irlba GIT_TAG v3.1.0 GIT_SHALLOW TRUE)
    FetchContent_Declare(umappp GIT_REPOSITORY https://github.com/libscran/umappp GIT_TAG v3.3.2 GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(umappp)
  endif()
  add_library(neo2p_umap STATIC gui/umap.cpp)
  target_include_directories(neo2p_umap PUBLIC gui)
  target_link_libraries(neo2p_umap PRIVATE neo2p libscran::umappp)
  neo2p_avx2(neo2p_umap)
  target_link_libraries(neo2p_roi_quality_test PRIVATE neo2p_umap)
  target_compile_definitions(neo2p_roi_quality_test PRIVATE NEO2P_TEST_UMAP)
  set(NEO2P_VIEW_SOURCES
    gui/main.cpp                # the command line: the window, the extraction and post-process windows, --screenshot
    gui/viewer_app.cpp          # the window (ViewerApp): opening a recording, the recent list, time and Z
    gui/viewer_corrections.cpp  # the motion correction, the 3D filters, the alignment to another day
    gui/viewer_export.cpp       # the TIFF export, the movie, the projections
    gui/viewer_controls.cpp     # the controls on the left
    gui/viewer_image.cpp        # the image on the right
    gui/viewer_rois.cpp         # the ROIs and their traces
    gui/viewer_volume.cpp       # the 3D view
    gui/volume3d.cpp            # its volume, built and drawn on the GPU
    gui/s2p_gui.cpp             # the signal extraction window
    gui/s2p_post_gui.cpp        # the post-process window
    gui/preprocess_gui.cpp     # advanced preprocessing preview
    gui/gui_settings.cpp        # ~/.neo2p/neo2p-view.json
    gui/ui/ui_language.cpp)     # the tooltips' language
  if(WIN32)
    add_executable(neo2p_view WIN32 res/neo2p.rc ${NEO2P_VIEW_SOURCES}
      gui/ui/gui_dx11.cpp)      # the window, Direct3D 11, ImGui
  else()
    add_executable(neo2p_view MACOSX_BUNDLE ${NEO2P_VIEW_SOURCES}
      gui/ui/gui_metal.mm       # the window, Metal, ImGui (gui_dx11.h's interface)
      mac/win_dialogs.mm        # the open / save / folder dialogs and ShellExecute (mac/compat/windows.h) over AppKit
      mac/volume3d_metal.mm     # the 3D view's renderer (volume3d.cpp is its Direct3D one)
      res/neo2p.icns)           # the icon (res/neo2p.svg drawn at 16 .. 1024 px with AppKit, then iconutil)
  endif()
  set_source_files_properties(gui/main.cpp PROPERTIES COMPILE_DEFINITIONS
    "NEO2P_VIEW_VERSION=\"${NEO2P_VIEW_VERSION}\";NEO2P_VIEW_COMMIT=\"${NEO2P_VIEW_COMMIT}\";NEO2P_VIEW_DIRTY=${NEO2P_VIEW_DIRTY};NEO2P_BUILD_NOTE=\"${NEO2P_BUILD_NOTE}\"")
  set_target_properties(neo2p_view PROPERTIES OUTPUT_NAME neo2p-view RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  # The logo on the start screen (res/neo2p-banner.png, the README's): its bytes in a header, written
  # when CMake configures (and again when the PNG changes), decoded by the system's codec (gui::decodePng).
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/res/neo2p-banner.png)
  file(READ ${CMAKE_CURRENT_SOURCE_DIR}/res/neo2p-banner.png _neo2p_banner HEX)
  string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _neo2p_banner "${_neo2p_banner}")
  string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" _neo2p_banner "${_neo2p_banner}")
  file(WRITE ${CMAKE_BINARY_DIR}/generated/neo2p_banner_png.h
    "// res/neo2p-banner.png (made by CMakeLists.txt)\n#pragma once\nstatic const unsigned char kNeo2pBannerPng[] = {\n${_neo2p_banner}};\n")
  target_include_directories(neo2p_view PRIVATE gui gui/ui ${CMAKE_BINARY_DIR}/generated)
  target_link_libraries(neo2p_view PRIVATE neo2p_umap)
  # MinGW GCC can emit a 32-byte aligned AVX spill in an inlined STL sort
  # (ExtractApp::rebuildRows) without realigning the Win64 ABI's 16-byte
  # stack. Keep the GUI translation units at baseline on this toolchain;
  # the numerical library still uses AVX2/FMA and the CPU guard stays on.
  if(NOT (MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"))
    neo2p_avx2(neo2p_view)
  endif()
  neo2p_cpu_guard(neo2p_view ON)
  if(WIN32)
    target_link_libraries(neo2p_view PRIVATE neo2p imgui d3d11 dxgi d3dcompiler dwmapi comdlg32 shell32 ole32 windowscodecs uuid)
    if(MINGW)
      target_link_options(neo2p_view PRIVATE -static -municode)
    endif()
  else()
    # (the library's mac/compat, its force-included win_crt_compat.h and Accelerate come with neo2p, PUBLIC)
    set_source_files_properties(gui/ui/gui_metal.mm mac/win_dialogs.mm mac/volume3d_metal.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_link_libraries(neo2p_view PRIVATE neo2p imgui
      "-framework Cocoa" "-framework Metal" "-framework MetalKit" "-framework QuartzCore" "-framework ImageIO"
      "-framework CoreGraphics" "-framework GameController")
    set_source_files_properties(res/neo2p.icns PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    set_target_properties(neo2p_view PROPERTIES MACOSX_BUNDLE_INFO_PLIST ${CMAKE_CURRENT_SOURCE_DIR}/mac/Info.plist.in)
    configure_file(mac/Info.plist.in ${CMAKE_CURRENT_BINARY_DIR}/neo2p-view.Info.plist @ONLY)  # (its version from project())
    # The bundle's Info.plist from mac/Info.plist.in after every build (CMake writes it only when it configures, so a clean
    # build left the bundle without it, and the Dock showed the generic icon).
    add_custom_command(TARGET neo2p_view POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_BINARY_DIR}/neo2p-view.Info.plist
              $<TARGET_BUNDLE_DIR:neo2p_view>/Contents/Info.plist
      COMMENT "Info.plist into neo2p-view.app")
    # The bundle sealed with an ad-hoc signature after that (the linker signs the binary alone, and the Info.plist copied
    # in after it left the bundle failing codesign --verify: a downloaded copy is then refused as damaged). Ad hoc here,
    # for one's own build; the download's copy is signed again with an Apple Developer ID and notarized
    # (tools/package_macos.sh, tools/sign_macos.sh).
    add_custom_command(TARGET neo2p_view POST_BUILD
      COMMAND codesign --force --sign - $<TARGET_BUNDLE_DIR:neo2p_view>
      COMMENT "neo2p-view.app signed ad hoc")
  endif()
endif()
