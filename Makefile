# Alphard: compila las herramientas de src/ y corre todas las pruebas.
#   make            herramientas (src/train, src/explore, src/chat, src/think, src/main)
#   make test       pruebas de C++ (build/tests) y de Python (voice/tests)
#   make clean      borra lo compilado
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -Wall -Wextra
OPT      ?= -O3 -march=native
TESTOPT  ?= -O2

TOOLS := train explore chat think main
TESTS := $(basename $(notdir $(wildcard src/tests/test_*.cpp)))
HEADERS := $(wildcard src/*.hpp)

.PHONY: all test test-cpp test-py clean
all: $(addprefix src/,$(TOOLS))

src/train: src/train.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(OPT) -pthread $< -o $@
src/%: src/%.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(OPT) $< -o $@

build/tests/%: src/tests/%.cpp $(HEADERS)
	@mkdir -p build/tests
	$(CXX) $(CXXFLAGS) $(TESTOPT) -Isrc $< -o $@

test: test-cpp test-py
test-cpp: $(addprefix build/tests/,$(TESTS))
	@for t in $^; do $$t > /dev/null || { echo "FALLA: $$t"; exit 1; }; echo "ok  $$t"; done
test-py:
	cd voice && python -m pytest tests -q -p no:cacheprovider

clean:
	rm -rf build $(addprefix src/,$(TOOLS))
