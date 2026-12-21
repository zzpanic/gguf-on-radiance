/* g4r_env.h -- the plugins' run-time settings. Each is named G4R_X; before the rename to g4r it was Q4G_X, and the old
 * name is still read when the new one isn't set (serve/coder-default.env still uses it). Both set to different values is
 * an error, which stops the engine with both named: it never picks one quietly. Any other name is read as it is. */
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

inline const char* g4r_getenv(const char* name) {
    const char* v = std::getenv(name);
    if (std::strncmp(name, "G4R_", 4) != 0) return v;
    const std::string old = std::string("Q4G_") + (name + 4);
    const char* o = std::getenv(old.c_str());
    if (v && o && std::strcmp(v, o) != 0) {
        std::fprintf(stderr, "g4r: %s=%s and %s=%s are both set and differ (%s is the old name): unset one\n", name, v,
                     old.c_str(), o, old.c_str());
        std::abort();
    }
    return v ? v : o;
}
