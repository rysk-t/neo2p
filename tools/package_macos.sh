#!/bin/sh
# neo2p: the macOS download (2026-11-28). Builds for Apple silicon and Intel Macs in one (./build.sh universal test),
# then dist/neo2p-<VERSION>-macos.zip: neo2p-view.app, neo2p (the command-line tool), README.md, README.ja.md, LICENSE,
# NOTICE.md. suite2p's default classifier is built into the programs (res/suite2p_classifier.json).
#
#   tools/package_macos.sh [VERSION]     VERSION: v1.0 etc. (default: v<the commit's day>-<hash>)
#
# Signed ad hoc only (CMakeLists.txt): without an Apple Developer ID and notarization, a downloaded copy is refused once by
# Gatekeeper and allowed in System Settings > Privacy & Security (Open Anyway), or with xattr -dr com.apple.quarantine.
set -e
cd "$(dirname "$0")/.."

if [ -n "$(git status --porcelain)" ]; then
  echo "Note: uncommitted changes: the build's version says -dirty."
fi
VERSION=${1:-v$(git log -1 --format=%cd --date=format:%Y%m%d)-$(git rev-parse --short HEAD)}
NAME=neo2p-$VERSION-macos

./build.sh public universal test dist

rm -rf "dist/$NAME" "dist/$NAME.zip"
mkdir -p "dist/$NAME"
ditto build/neo2p-view.app "dist/$NAME/neo2p-view.app"
cp build/neo2p README.md README.ja.md LICENSE NOTICE.md "dist/$NAME/"
# (a universal binary comes from the linker without a signature on every slice; the app is sealed in the build)
codesign --force --sign - "dist/$NAME/neo2p"
codesign --verify --deep --strict "dist/$NAME/neo2p-view.app"
codesign --verify --strict "dist/$NAME/neo2p"
for f in "dist/$NAME/neo2p" "dist/$NAME/neo2p-view.app/Contents/MacOS/neo2p-view"; do
  echo "$f: $(lipo -archs "$f")"
done
(cd dist && ditto -c -k --norsrc --noextattr --keepParent "$NAME" "$NAME.zip")  # (no ._ files of the extended attributes)
echo
echo "Done: dist/$NAME.zip"
shasum -a 256 "dist/$NAME.zip"
