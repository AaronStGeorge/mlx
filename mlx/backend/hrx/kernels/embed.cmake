file(READ "${INPUT}" bytes HEX)
string(REGEX REPLACE "(..)" "0x\\1," bytes "${bytes}")
get_filename_component(name "${INPUT}" NAME_WE)
file(WRITE "${OUTPUT}"
     "alignas(64) constexpr unsigned char ${name}[] = {${bytes}};\n")
