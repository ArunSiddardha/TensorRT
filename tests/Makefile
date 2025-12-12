# Makefile for Issue #4617 Tests
# Comprehensive test suite for TensorRT dynamic loading fix

CXX := g++
CXXFLAGS := -std=c++14 -Wall -Wextra -O2 -pthread -I../include
LDFLAGS := -ldl -pthread

# Test executables
TEST_REPRODUCER := test_issue_4617
TEST_UNIT := test_builder_resource_manager

# Source files
REPRODUCER_SRC := test_issue_4617_reproducer.cpp
UNIT_SRC := test_builder_resource_manager.cpp

# Build targets
.PHONY: all clean test test-reproducer test-unit help

all: $(TEST_REPRODUCER) $(TEST_UNIT)

$(TEST_REPRODUCER): $(REPRODUCER_SRC)
	@echo "Building reproducer test..."
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)
	@echo "✓ Built: $(TEST_REPRODUCER)"

$(TEST_UNIT): $(UNIT_SRC)
	@echo "Building unit tests..."
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)
	@echo "✓ Built: $(TEST_UNIT)"

test: test-unit test-reproducer
	@echo ""
	@echo "========================================="
	@echo "All tests completed!"
	@echo "========================================="

test-unit: $(TEST_UNIT)
	@echo ""
	@echo "========================================="
	@echo "Running Unit Tests"
	@echo "========================================="
	./$(TEST_UNIT)

test-reproducer: $(TEST_REPRODUCER)
	@echo ""
	@echo "========================================="
	@echo "Running Reproducer Tests"
	@echo "========================================="
	@echo "Note: This test requires TensorRT 10.x to be installed"
	@echo "      and libnvinfer.so.10 to be in LD_LIBRARY_PATH"
	@echo ""
	@if [ -z "$$LD_LIBRARY_PATH" ]; then \
		echo "Warning: LD_LIBRARY_PATH is not set"; \
	fi
	LD_LIBRARY_PATH=$(LD_LIBRARY_PATH):. ./$(TEST_REPRODUCER) || \
		echo "Note: Reproducer test may fail if TensorRT is not installed"

clean:
	@echo "Cleaning test artifacts..."
	rm -f $(TEST_REPRODUCER) $(TEST_UNIT)
	@echo "✓ Cleaned"

help:
	@echo "Issue #4617 Test Suite Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all            - Build all tests (default)"
	@echo "  test           - Build and run all tests"
	@echo "  test-unit      - Build and run unit tests"
	@echo "  test-reproducer- Build and run reproducer tests"
	@echo "  clean          - Remove built artifacts"
	@echo "  help           - Show this help message"
	@echo ""
	@echo "Tests:"
	@echo "  $(TEST_UNIT)"
	@echo "    - Unit tests for BuilderResourceManager"
	@echo "    - Tests reference counting, thread safety, RAII guards"
	@echo "    - Does not require TensorRT installation"
	@echo ""
	@echo "  $(TEST_REPRODUCER)"
	@echo "    - Reproducer for the original issue"
	@echo "    - Tests dynamic loading/unloading of TensorRT"
	@echo "    - Requires TensorRT 10.x installation"
	@echo ""
	@echo "Requirements:"
	@echo "  - g++ with C++14 support"
	@echo "  - pthread library"
	@echo "  - For reproducer: TensorRT 10.x in LD_LIBRARY_PATH"
	@echo ""
	@echo "Example usage:"
	@echo "  make              # Build all tests"
	@echo "  make test-unit    # Run unit tests only"
	@echo "  make test         # Run all tests"
	@echo "  make clean        # Clean build artifacts"
