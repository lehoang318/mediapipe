#include <face/ini.hpp>

#include <string>

namespace face {
namespace {

std::string trim(const std::string& text) {
  const auto begin = text.find_first_not_of(" \t\r");
  if (begin == std::string::npos) return "";
  const auto end = text.find_last_not_of(" \t\r");
  return text.substr(begin, end - begin + 1);
}

}  // namespace

bool ParseIni(std::istream& in, IniSections* out, std::string* error) {
  out->clear();
  std::string line;
  std::string section;
  bool in_section = false;
  size_t number = 0;
  auto fail = [&](const std::string& message) {
    *error = "line " + std::to_string(number) + ": " + message;
    return false;
  };
  while (std::getline(in, line)) {
    ++number;
    const std::string text = trim(line);
    if (text.empty() || text[0] == '#' || text[0] == ';') continue;
    if (text[0] == '[') {
      if (text.back() != ']') return fail("section header must end with ']'");
      const std::string name = trim(text.substr(1, text.size() - 2));
      if (name.empty()) return fail("empty section name");
      if (out->count(name)) return fail("duplicate section [" + name + "]");
      section = name;
      in_section = true;
      (*out)[section];
      continue;
    }
    if (!in_section) return fail("key before the first [section]");
    const auto eq = text.find('=');
    if (eq == std::string::npos) return fail("expected key = value");
    const std::string key = trim(text.substr(0, eq));
    if (key.empty()) return fail("empty key");
    auto& values = (*out)[section];
    if (values.count(key)) {
      return fail("duplicate key " + key + " in [" + section + "]");
    }
    values[key] = trim(text.substr(eq + 1));
  }
  return true;
}

}  // namespace face
