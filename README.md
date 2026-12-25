# Alphard 🌟

A little classical AI that implements fundamental linear algebra concepts like embeddings (word2vec type) and conversational behaviour, including simple attention and neurotransmitters, and trained with simple datasets.

## Usage

```bash
cd src
g++ -std=c++17 -O3 -march=native -ffast-math -pthread train.cpp -o train
g++ -std=c++17 -O3 -march=native explore.cpp -o explore
g++ -std=c++17 -O3 -march=native chat.cpp -o chat
./chat ../models/full/vectors.txt
```

Tests: each `test_*.cpp` is a program. For example,
`g++ -std=c++17 test_mood.cpp -o test_mood && ./test_mood`.

