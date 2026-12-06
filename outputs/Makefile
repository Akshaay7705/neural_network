CXX = g++
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra
all: nn
nn: main.cpp matrix.h layers.h optimizer.h data.h network.h
	$(CXX) $(CXXFLAGS) main.cpp -o nn
run: nn
	./nn
clean:
	rm -f nn
.PHONY: all run clean
