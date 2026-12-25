#!/bin/sh
# neo2p: build on macOS in one step: the command-line tool and the window (neo2p-view.app).
#
#   ./build.sh          build neo2p and neo2p-view.app into build/  (Release)
#   ./build.sh test     ... and run the tests
#   ./build.sh nogui    the command-line tool alone (no Dear ImGui / ImPlot fetched)
#   ./build.sh universal  for Apple silicon and Intel Macs in one (arm64 + x86_64; to give away), else this Mac's alone
#   ./build.sh noavx2   for x86-64 CPUs without AVX2 and FMA
#   ./build.sh dist     as the download's script builds (tools/package_macos.sh); else the version says "own build"
#   ./build.sh public   public build (DeepCAD-RT unavailable); default: laboratory build
#
# The words can be combined (./build.sh nogui test).
# Needs CMake 3.20+ and the Xcode command line tools (xcode-select --install; cmake: brew install cmake).
# The first build fetches nlohmann/json (and, for the window, Dear ImGui, ImPlot, umappp and the libraries it includes; Eigen from GitLab) from GitHub, so it needs the network once.
set -e
cd "$(dirname "$0")"

if ! command -v cmake >/dev/null 2>&1; then
  echo "CMake is not installed. On macOS: brew install cmake (or https://cmake.org/download/), then run this again."
  exit 1
fi

GUI=ON
TEST=0
ARCHS=""
AVX2=ON
DIST=OFF
PUBLIC=OFF
for a in "$@"; do
  case "$a" in
    nogui) GUI=OFF ;;
    test) TEST=1 ;;
    universal) ARCHS="arm64;x86_64" ;;
    noavx2) AVX2=OFF ;;
    dist) DIST=ON ;;
    public) PUBLIC=ON ;;
    *) echo "Unknown option: $a (test, nogui, universal, noavx2, dist, public)"; exit 1 ;;
  esac
done

BUILD=build
JOBS=$( (sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4) )
# (the window, the deployment target and the architectures given each time: a build/ configured before keeps its cache
# otherwise; no architectures: this Mac's)
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DNEO2P_BUILD_GUI=$GUI -DNEO2P_REQUIRE_AVX2=$AVX2 -DNEO2P_DIST_BUILD=$DIST -DNEO2P_PUBLIC_BUILD=$PUBLIC -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 "-DCMAKE_OSX_ARCHITECTURES=$ARCHS"
cmake --build "$BUILD" -j "$JOBS"

if [ "$TEST" = 1 ]; then
  failed=0
  for t in fft linalg day_align nd2 dcimg tiff local_cache roi_quality optimize lccd soma cnn cellpose suite2p_project scan_correct preprocess perf_mc raw_extract denoise scatter_trace plane_grid plane_slots roi_cluster roi_wand; do
    if [ -x "$BUILD/neo2p_${t}_test" ]; then
      if "$BUILD/neo2p_${t}_test" >"$BUILD/test_$t.log" 2>&1; then echo "  ok     neo2p_${t}_test"; else echo "  FAILED neo2p_${t}_test ($BUILD/test_$t.log)"; failed=1; fi
    fi
  done
  [ "$failed" = 0 ] || exit 1
fi

echo
echo "Done: $BUILD/neo2p"
if [ -d "$BUILD/neo2p-view.app" ]; then echo "      $BUILD/neo2p-view.app  (open $BUILD/neo2p-view.app)"; fi
