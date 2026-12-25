#!/bin/sh
# neo2p: Apple Developer ID signing and notarization of the macOS download's folder (tools/package_macos.sh calls
# this when NEO2P_CODESIGN_IDENTITY is set; it can also be run again on a dist/neo2p-<VERSION>-macos folder).
#
#   NEO2P_CODESIGN_IDENTITY="Developer ID Application: NAME (TEAMID)" \
#   NEO2P_NOTARY_PROFILE=PROFILE  tools/sign_macos.sh dist/neo2p-<VERSION>-macos
#
#   NEO2P_CODESIGN_IDENTITY   the signing identity in the keychain (security find-identity -v -p codesigning)
#   NEO2P_NOTARY_PROFILE      notarytool's keychain profile (xcrun notarytool store-credentials PROFILE); unset: the
#                             folder is signed but not sent to Apple, and Gatekeeper still refuses a downloaded copy
#
# Every Mach-O file in the folder is signed with the hardened runtime and a secure timestamp, without entitlements
# (the programs load Apple's own libraries only). With a profile, the folder is sent to Apple as one zip, so the
# command-line neo2p is notarized too, and the ticket is stapled to each .app (a bare program cannot carry one:
# Gatekeeper looks it up online). The zip to give away is made afterwards, by tools/package_macos.sh.
set -eu

DIR=${1:?usage: tools/sign_macos.sh FOLDER   (NEO2P_CODESIGN_IDENTITY, NEO2P_NOTARY_PROFILE)}
ID=${NEO2P_CODESIGN_IDENTITY:?NEO2P_CODESIGN_IDENTITY is not set (security find-identity -v -p codesigning)}
PROFILE=${NEO2P_NOTARY_PROFILE:-}
[ -d "$DIR" ] || { echo "$DIR: no such folder"; exit 1; }
DIR=$(cd "$DIR" && pwd -P)

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

sign() {  # sign FILE-OR-BUNDLE [codesign's options]
  target=$1
  shift
  codesign --force --options runtime --timestamp --sign "$ID" "$@" "$target"
  what=$(codesign -dvv "$target" 2>&1)
  case "$what" in *"flags="*runtime*) ;; *) echo "$target: signed without the hardened runtime"; exit 1 ;; esac
  case "$what" in *"Timestamp="*) ;; *) echo "$target: signed without a secure timestamp"; exit 1 ;; esac
  echo "  signed $target"
}

# Inside out: the programs outside a bundle and anything a bundle carries besides its main program, then the bundles.
find "$DIR" -type f | while IFS= read -r f; do
  case "$(file -b "$f")" in *Mach-O*) ;; *) continue ;; esac
  case "$f" in
    *.app/Contents/MacOS/*) ;;  # (sealed with its bundle below)
    *.app/*) sign "$f" ;;
    *) sign "$f" --identifier "com.github.rysk-t.$(basename "$f")" ;;
  esac
done
find "$DIR" -type d -name '*.app' | while IFS= read -r app; do
  sign "$app"
  codesign --verify --deep --strict "$app"
done

if [ -z "$PROFILE" ]; then
  echo "Signed, not notarized (NEO2P_NOTARY_PROFILE is not set): Gatekeeper still refuses a downloaded copy."
  exit 0
fi

ditto -c -k --norsrc --noextattr --keepParent "$DIR" "$TMP/submit.zip"
echo "Sending to Apple's notary service (profile $PROFILE) ..."
xcrun notarytool submit "$TMP/submit.zip" --keychain-profile "$PROFILE" --wait --output-format json >"$TMP/submit.json" || true
status=$(plutil -extract status raw -o - "$TMP/submit.json" 2>/dev/null || true)
id=$(plutil -extract id raw -o - "$TMP/submit.json" 2>/dev/null || true)
if [ "$status" != "Accepted" ]; then
  echo "Notarization: ${status:-no answer} (submission ${id:-unknown})"
  cat "$TMP/submit.json"
  echo
  [ -z "$id" ] || xcrun notarytool log "$id" --keychain-profile "$PROFILE" || true
  exit 1
fi
echo "  notarized: submission $id"
find "$DIR" -type d -name '*.app' | while IFS= read -r app; do
  xcrun stapler staple "$app"
  xcrun stapler validate "$app"
  codesign --verify --deep --strict "$app"
  spctl -a -vv "$app"
done
echo "Signed, notarized and stapled: $DIR"
