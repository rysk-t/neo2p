#!/bin/sh
# neo2p: the macOS download (2026-11-28). Builds for Apple silicon and Intel Macs in one (./build.sh universal test),
# then dist/neo2p-<VERSION>-macos.zip: neo2p-view.app, neo2p (the command-line tool), README.md, README.ja.md, LICENSE,
# Max guides, NOTICE.md. suite2p's default classifier is built into the programs (res/suite2p_classifier.json).
#
#   tools/package_macos.sh [VERSION]     VERSION: v1.0 etc. (default: v<the commit's day>-<hash>)
#
# Signed ad hoc by default (CMakeLists.txt): a downloaded copy is then refused once by Gatekeeper and allowed in
# System Settings > Privacy & Security (Open Anyway), or with xattr -dr com.apple.quarantine.
# With an Apple Developer ID, the copies in the zip are signed and notarized instead (tools/sign_macos.sh):
#
#   NEO2P_CODESIGN_IDENTITY="Developer ID Application: NAME (TEAMID)" NEO2P_NOTARY_PROFILE=PROFILE tools/package_macos.sh [VERSION]
#
# (NEO2P_NOTARY_PROFILE: xcrun notarytool store-credentials PROFILE. Without it the zip is signed but not notarized.)
set -e
cd "$(dirname "$0")/.."

SIGN_ID=${NEO2P_CODESIGN_IDENTITY:-}
NOTARY=${NEO2P_NOTARY_PROFILE:-}
if [ -n "$NOTARY" ] && [ -z "$SIGN_ID" ]; then
  echo "NEO2P_NOTARY_PROFILE is set without NEO2P_CODESIGN_IDENTITY: Apple notarizes Developer ID signed programs only."
  exit 1
fi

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
mkdir -p "dist/$NAME/docs"
cp docs/neosoma-max.md docs/neosoma-max.ja.md docs/neosoma-max-models.md docs/neosoma-max-models.ja.md "dist/$NAME/docs/"
if [ -n "$SIGN_ID" ]; then
  sh tools/sign_macos.sh "dist/$NAME"
else
  # (a universal binary comes from the linker without a signature on every slice; the app is sealed in the build)
  codesign --force --sign - "dist/$NAME/neo2p"
fi
codesign --verify --deep --strict "dist/$NAME/neo2p-view.app"
codesign --verify --strict "dist/$NAME/neo2p"
for f in "dist/$NAME/neo2p" "dist/$NAME/neo2p-view.app/Contents/MacOS/neo2p-view"; do
  echo "$f: $(lipo -archs "$f")"
done
(cd dist && ditto -c -k --norsrc --noextattr --keepParent "$NAME" "$NAME.zip")  # (no ._ files of the extended attributes)
# The zip as a download unpacks it: the signatures hold, and a notarized app keeps its ticket and passes Gatekeeper.
CHECK=$(mktemp -d)
ditto -x -k "dist/$NAME.zip" "$CHECK"
codesign --verify --deep --strict "$CHECK/$NAME/neo2p-view.app"
codesign --verify --strict "$CHECK/$NAME/neo2p"
if [ -n "$NOTARY" ]; then
  xcrun stapler validate "$CHECK/$NAME/neo2p-view.app"
  spctl -a -vv "$CHECK/$NAME/neo2p-view.app"
fi
rm -rf "$CHECK"
echo
if [ -n "$NOTARY" ]; then echo "Done: dist/$NAME.zip (Developer ID signed, notarized)"
elif [ -n "$SIGN_ID" ]; then echo "Done: dist/$NAME.zip (Developer ID signed, NOT notarized: set NEO2P_NOTARY_PROFILE)"
else echo "Done: dist/$NAME.zip (signed ad hoc)"
fi
shasum -a 256 "dist/$NAME.zip"
