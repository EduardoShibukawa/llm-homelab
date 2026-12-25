CXX      := clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic -Isrc
OBJCFLAGS = $(CXXFLAGS) -fobjc-arc
LDFLAGS  ?=
FRAMEWORKS := -framework Metal -framework Foundation -framework Accelerate -framework ImageIO -framework CoreGraphics

SRC_CPP := src/main.cpp \
           src/cache/crc32c.cpp \
           src/cache/rolling_hash.cpp \
           src/cache/ssd_cache.cpp \
           src/engine/qwen4_engine.cpp \
           src/server/server.cpp \
           src/util/json.cpp \
           src/model/safetensors.cpp \
           src/model/config.cpp \
           src/tokenizer/tokenizer.cpp \
           src/mem/prefault.cpp
SRC_MM := src/mem/gpu.mm src/engine/metal_ops.mm src/vision/vision.mm
OBJS := $(patsubst %.cpp,build/obj/%.o,$(SRC_CPP)) $(patsubst %.mm,build/obj/%.o,$(SRC_MM))
BIN := build/botdev-port

.PHONY: all clean test

all: $(BIN)

$(BIN): $(OBJS)
	@mkdir -p build
	$(CXX) -o $@ $(OBJS) $(LDFLAGS) $(FRAMEWORKS)

build/obj/%.o: %.cpp $(wildcard src/**/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/obj/%.o: %.mm $(wildcard src/**/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(OBJCFLAGS) -c $< -o $@

test: $(BIN)
	$(BIN) --self-test

clean:
	rm -rf build
