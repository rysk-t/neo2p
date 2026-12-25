# Build-time conversion only, to little-endian 32-bit words. Light's input is float32, exported with frozen BatchNorm.
# Max's is a whole .n2pm file (tools/convert_max_weights.py). MODEL is for the message, KEY the constant with the SHA-256.
cmake_minimum_required(VERSION 3.20)
file(SHA256 "${INPUT}" digest)
file(STRINGS "${CONSTANTS}" signature REGEX "^inline constexpr char ${KEY}\\[")
string(FIND "${signature}" "\"${digest}\"" pos)
if(pos LESS 0)
  message(FATAL_ERROR "${MODEL} weights do not match the SHA-256 in ${CONSTANTS}")
endif()
file(READ "${INPUT}" words HEX)
string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1u,\n" words "${words}")
file(WRITE "${OUTPUT}" "${words}")
