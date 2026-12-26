#pragma once

// Escritura de JSON a mano, lo justo para la salida JSONL de think.cpp.
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <string_view>

// Una cadena entre comillas. Comillas, barra invertida y caracteres de control se escapan;
// el UTF-8 se deja tal cual.
inline void json_string(std::ostream& out, std::string_view s) {
    out.put('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (c < 0x20) {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c) << std::dec << std::setfill(' ');
                } else {
                    out.put(static_cast<char>(c));
                }
        }
    }
    out.put('"');
}

// Un número con todos sus dígitos. JSON no tiene NaN ni infinito: esos salen como null.
inline void json_number(std::ostream& out, double v) {
    if (!std::isfinite(v)) {
        out << "null";
        return;
    }
    const auto precision = out.precision(17);
    out << v;
    out.precision(precision);
}

// [a,b,c] con write(out, elemento) para cada uno.
template <typename Range, typename Write>
void json_array(std::ostream& out, const Range& items, Write write) {
    out.put('[');
    std::size_t i = 0;
    for (const auto& item : items) {
        if (i++) out.put(',');
        write(out, item);
    }
    out.put(']');
}
