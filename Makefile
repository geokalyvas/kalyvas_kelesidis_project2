CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -march=native -fopenmp `pkg-config --cflags opencv4` -isystem /usr/include/eigen3
LDFLAGS = -fopenmp `pkg-config --libs opencv4`

OBJS = main.o utils.o image_processing.o search_methods.o evaluation.o lsh.o hypercube.o ivfflat.o ivfpq.o geometry.o
EXEC = verify

.PHONY: all clean

all: $(EXEC)

$(EXEC): $(OBJS)
	$(CXX) $(OBJS) -o $(EXEC) $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

main.o: main.cpp utils.hpp image_processing.hpp search_methods.hpp evaluation.hpp geometry.hpp lsh.hpp hypercube.hpp ivfflat.hpp ivfpq.hpp
utils.o: utils.cpp utils.hpp
image_processing.o: image_processing.cpp image_processing.hpp utils.hpp
search_methods.o: search_methods.cpp search_methods.hpp
evaluation.o: evaluation.cpp evaluation.hpp
geometry.o: geometry.cpp geometry.hpp image_processing.hpp
lsh.o: lsh.cpp lsh.hpp search_methods.hpp
hypercube.o: hypercube.cpp hypercube.hpp search_methods.hpp
ivfflat.o: ivfflat.cpp ivfflat.hpp search_methods.hpp
ivfpq.o: ivfpq.cpp ivfpq.hpp search_methods.hpp

clean:
	rm -f $(OBJS) $(EXEC)