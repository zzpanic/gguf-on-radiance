/* g4r_env.h -- the plugins' run-time settings. Each is named G4R_X; before the rename to g4r it was Q4G_X, and the old
 * name is still read when the new one isn't set (serve/coder-default.env still uses it). Any other name is read as it is. */
#pragma once
#include <cstdlib>
#include <cstring>
#include <string>

inline const char* g4r_getenv(const char* name) {
    const char* v = std::getenv(name);
    if (v || std::strncmp(name, "G4R_", 4) != 0) return v;
    return std::getenv((std::string("Q4G_") + (name + 4)).c_str());
}
