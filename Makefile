CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -march=native -ffast-math -fopenmp `pkg-config --cflags opencv4`
LDFLAGS = -fopenmp `pkg-config --libs opencv4`

OBJS = main.o utils.o image_processing.o search_methods.o evaluation.o lsh.o hypercube.o ivfflat.o ivfpq.o
EXEC = search

.PHONY: all clean

all: $(EXEC)

$(EXEC): $(OBJS)
	$(CXX) $(OBJS) -o $(EXEC) $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Εξαρτήσεις αρχείων επικεφαλίδας (Header Dependencies)
main.o: main.cpp utils.hpp image_processing.hpp
utils.o: utils.cpp utils.hpp
image_processing.o: image_processing.cpp image_processing.hpp
search_methods.o: search_methods.cpp search_methods.hpp
evaluation.o: evaluation.cpp evaluation.hpp
lsh.o: lsh.cpp lsh.hpp search_methods.hpp
hypercube.o: hypercube.cpp hypercube.hpp search_methods.hpp
ivfflat.o: ivfflat.cpp ivfflat.hpp search_methods.hpp
ivfpq.o: ivfpq.cpp ivfpq.hpp search_methods.hpp

clean:
	rm -f $(OBJS) $(EXEC)