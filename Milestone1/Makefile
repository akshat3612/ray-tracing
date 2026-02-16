CC = gcc-15
CFLAGS = -O3 -march=native -Wall -ffast-math
LDFLAGS = -lm
TARGET = ray
SRCS = raytracing.c timer.c pcg_basic.c

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

run: $(TARGET)
	./$(TARGET) 4 4 -1 2 2 0 12 0 6

plot:
	python3 snapshot.py

clean:
	rm -f $(TARGET) ray_traced.bin Ray_Traced_Sphere_Rendering.png

.PHONY: all run plot report clean
