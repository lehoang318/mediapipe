#pragma once

#include <istream>
#include <map>
#include <string>

namespace face {

// Sections map section name -> (key -> raw value). Values are unparsed text.
using IniSections = std::map<std::string, std::map<std::string, std::string>>;

// Parses the config file subset documented in config.hpp:
//   - blank lines and lines starting with '#' or ';' are ignored;
//   - "[name]" starts a section; "key = value" sets a key in the current one;
//   - surrounding spaces and tabs are trimmed; there are no inline comments,
//     quoting, escapes or continuation lines;
//   - keys before the first section, duplicate sections and duplicate keys
//     are errors.
// Returns false with *error set to "line N: ..." on failure.
bool ParseIni(std::istream& in, IniSections* out, std::string* error);

}  // namespace face
