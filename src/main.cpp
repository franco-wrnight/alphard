#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <random>
#include "vector.hpp"

int main() {
    std::ifstream archivo;
    const char* rutas[] = {
        "palabras_es.txt",
        "../palabras_es.txt",
        "src/palabras_es.txt",
        "/home/franco/src/AI-works/palabras_es.txt",
        "/home/franco/src/AI-works/src/palabras_es.txt"
    };

    for (const char* ruta : rutas) {
        archivo.clear();
        archivo.open(ruta);
        if (archivo.is_open()) {
            std::cout << "Abierto desde: " << ruta << "\n";
            break;
        }
    }

    if (!archivo.is_open()) {
        std::cerr << "Error al abrir palabras_es.txt\n";
        return 1;
    }

    std::unordered_map<std::string, Vector> embeddings;
    embeddings.reserve(85000);

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::string linea;
    while (std::getline(archivo, linea)) {
        if (linea.empty()) continue;

        std::istringstream entrada(linea);
        std::string palabra;
        double x, y, z;

        if (entrada >> palabra) {
            if (entrada >> x >> y >> z) {
                embeddings.emplace(palabra, Vector({x, y, z}));
            } else {
                embeddings.emplace(palabra, Vector({dist(gen), dist(gen), dist(gen)}));
            }
        }
    }
    archivo.close();

    std::cout << "Cargados " << embeddings.size() << " vectores. En standby.\n";

    std::string cmd;
    while (std::cout << "> " && std::cin >> cmd) {

        if (cmd == "exit") {
            break;
        }

        if(cmd == "export"){
            std::ofstream embeddingsFile("embeddings.txt");
            if (!embeddingsFile.is_open()) {
                std::cerr << "Error al abrir embeddings.txt\n";
                continue;
            }
            for(const auto& pair : embeddings) {
                const std::string& palabra = pair.first;
                const Vector& v = pair.second;
                embeddingsFile << palabra << " " << v[0] << " " << v[1] << " " << v[2] << "\n";
            }
            embeddingsFile.close();
            continue;
        }

        if (cmd == "dot") {
            std::string a, b;
            if (!(std::cin >> a >> b)) break;
            auto ia = embeddings.find(a), ib = embeddings.find(b);
            if (ia == embeddings.end() || ib == embeddings.end())
                std::cout << "Palabra no encontrada.\n";
            else
                std::cout << a << " · " << b << " = " << ia->second.dot(ib->second) << "\n";
            continue;
        }

        if (cmd == "norm") {
            std::string a;
            if (!(std::cin >> a)) break;
            auto ia = embeddings.find(a);
            if (ia == embeddings.end())
                std::cout << "Palabra no encontrada.\n";
            else
                std::cout << "‖" << a << "‖ = " << ia->second.norm() << "\n";
            continue;
        }

        if (cmd == "cosine") {
            std::string a, b;
            if (!(std::cin >> a >> b)) break;
            auto ia = embeddings.find(a), ib = embeddings.find(b);
            if (ia == embeddings.end() || ib == embeddings.end())
                std::cout << "Palabra no encontrada.\n";
            else
                std::cout << "cos(" << a << ", " << b << ") = " << ia->second.cosine(ib->second) << "\n";
            continue;
        }

        auto it = embeddings.find(cmd);
        if (it != embeddings.end()) {
            const Vector& v = it->second;
            std::cout << "(" << v[0] << ", " << v[1] << ", " << v[2] << ")\n";
        } else {
            std::cout << "Palabra no encontrada.\n";
        }
    }

    return 0;
}
