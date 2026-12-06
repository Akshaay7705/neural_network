CXX = g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
all: nn
nn: work/main.cpp work/matrix.h work/layers.h work/optimizer.h work/data.h work/network.h
	$(CXX) $(CXXFLAGS) -Iwork work/main.cpp -o nn
run: nn
	./nn
clean:
	rm -f nn
.PHONY: all run clean
