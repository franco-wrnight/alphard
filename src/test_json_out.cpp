// Prueba json_out.hpp: escapeo de cadenas, números y listas.
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "json_out.hpp"

int failures = 0;

void check(bool ok, const char* name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) ++failures;
}

std::string escaped(const std::string& s) {
    std::ostringstream out;
    json_string(out, s);
    return out.str();
}

std::string number(double v) {
    std::ostringstream out;
    json_number(out, v);
    return out.str();
}

int main() {
    check(escaped("hola") == "\"hola\"", "sin especiales se deja tal cual");
    check(escaped("di \"hola\"") == "\"di \\\"hola\\\"\"", "comillas se escapan");
    check(escaped("ruta\\archivo") == "\"ruta\\\\archivo\"", "barra invertida se escapa");
    check(escaped("uno\ndos") == "\"uno\\ndos\"", "salto de línea se escapa");
    check(escaped("a\tb") == "\"a\\tb\"", "tabulador se escapa");
    check(escaped("a\rb") == "\"a\\rb\"", "retorno de carro se escapa");
    check(escaped("a\x01""b") == "\"a\\u0001b\"", "carácter de control se escapa como \\u0001");
    check(escaped("") == "\"\"", "cadena vacía");
    check(escaped("café mañana") == "\"café mañana\"", "UTF-8 se deja tal cual");
    check(escaped("dijo: \"¡qué día!\"\n") == "\"dijo: \\\"¡qué día!\\\"\\n\"", "mezcla de comillas, UTF-8 y salto");

    check(number(0.1) == "0.10000000000000001", "número con todos sus dígitos");
    check(number(2) == "2", "entero sin decimales");
    check(number(std::nan("")) == "null", "NaN sale como null");
    check(number(INFINITY) == "null", "infinito sale como null");
    {
        std::ostringstream out;
        out << 1.0 / 3;
        json_number(out, 0.5);
        out << ' ' << 1.0 / 3;
        check(out.str() == "0.3333330.5 0.333333", "no cambia la precisión del stream");
    }

    std::ostringstream list;
    json_array(list, std::vector<int>{1, 2, 3}, [](std::ostream& o, int v) { o << v; });
    check(list.str() == "[1,2,3]", "lista con comas");
    std::ostringstream empty;
    json_array(empty, std::vector<int>{}, [](std::ostream& o, int v) { o << v; });
    check(empty.str() == "[]", "lista vacía");

    return failures == 0 ? 0 : 1;
}
