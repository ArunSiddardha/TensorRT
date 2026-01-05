/*
 * Test case for GitHub Issue #4663 fix
 * 
 * This test verifies that the tacticDRAM memory pool limit can be set
 * via the BuildOptions structure and properly applied to the builder config.
 */

#include "samples/common/sampleOptions.h"
#include "samples/common/sampleEngines.h"
#include "NvInfer.h"
#include <iostream>
#include <cassert>
#include <memory>

using namespace nvinfer1;
using namespace sample;

// Mock logger for testing
class TestLogger : public ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kINFO)
        {
            std::cout << "[TRT] " << msg << std::endl;
        }
    }
} gLogger;

void testBuildOptionsHasTacticDRAMField()
{
    std::cout << "\n=== Test 1: BuildOptions has tacticDRAM field ===" << std::endl;
    
    BuildOptions options;
    
    // Verify default value is -1.0
    assert(options.tacticDRAM == -1.0);
    std::cout << "✓ Default tacticDRAM value is -1.0" << std::endl;
    
    // Set a value
    options.tacticDRAM = 8192.0; // 8 GB in MB
    assert(options.tacticDRAM == 8192.0);
    std::cout << "✓ Can set tacticDRAM value" << std::endl;
    
    std::cout << "Test 1 PASSED" << std::endl;
}

void testSetMemoryPoolLimitsWithTacticDRAM()
{
    std::cout << "\n=== Test 2: setMemoryPoolLimits applies tacticDRAM ===" << std::endl;
    
    // Create builder and config
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(gLogger));
    if (!builder)
    {
        std::cerr << "✗ Failed to create builder" << std::endl;
        return;
    }
    
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config)
    {
        std::cerr << "✗ Failed to create builder config" << std::endl;
        return;
    }
    
    // Create BuildOptions with tacticDRAM set
    BuildOptions options;
    options.tacticDRAM = 8192.0; // 8 GB in MB
    
    // Apply memory pool limits
    samplesCommon::setMemoryPoolLimits(*config, options);
    
    // Verify the limit was set
    size_t tacticDramLimit = config->getMemoryPoolLimit(MemoryPoolType::kTACTIC_DRAM);
    size_t expectedLimit = static_cast<size_t>(8192.0 * 1024 * 1024); // 8 GB in bytes
    
    std::cout << "Expected TACTIC_DRAM limit: " << expectedLimit << " bytes" << std::endl;
    std::cout << "Actual TACTIC_DRAM limit: " << tacticDramLimit << " bytes" << std::endl;
    
    assert(tacticDramLimit == expectedLimit);
    std::cout << "✓ TACTIC_DRAM limit correctly set to 8 GB" << std::endl;
    
    std::cout << "Test 2 PASSED" << std::endl;
}

void testDefaultBehaviorWhenTacticDRAMNotSet()
{
    std::cout << "\n=== Test 3: Default behavior when tacticDRAM not set ===" << std::endl;
    
    // Create builder and config
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(gLogger));
    if (!builder)
    {
        std::cerr << "✗ Failed to create builder" << std::endl;
        return;
    }
    
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config)
    {
        std::cerr << "✗ Failed to create builder config" << std::endl;
        return;
    }
    
    // Get default TACTIC_DRAM limit before setting anything
    size_t defaultLimit = config->getMemoryPoolLimit(MemoryPoolType::kTACTIC_DRAM);
    std::cout << "Default TACTIC_DRAM limit: " << defaultLimit << " bytes" << std::endl;
    
    // Create BuildOptions without setting tacticDRAM (should be -1.0)
    BuildOptions options;
    assert(options.tacticDRAM == -1.0);
    
    // Apply memory pool limits
    samplesCommon::setMemoryPoolLimits(*config, options);
    
    // Verify the limit remains at default (not changed)
    size_t limitAfter = config->getMemoryPoolLimit(MemoryPoolType::kTACTIC_DRAM);
    std::cout << "TACTIC_DRAM limit after setMemoryPoolLimits: " << limitAfter << " bytes" << std::endl;
    
    assert(limitAfter == defaultLimit);
    std::cout << "✓ TACTIC_DRAM limit unchanged when not explicitly set" << std::endl;
    
    std::cout << "Test 3 PASSED" << std::endl;
}

void testMultipleMemoryPoolLimits()
{
    std::cout << "\n=== Test 4: Setting multiple memory pool limits ===" << std::endl;
    
    // Create builder and config
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(gLogger));
    if (!builder)
    {
        std::cerr << "✗ Failed to create builder" << std::endl;
        return;
    }
    
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config)
    {
        std::cerr << "✗ Failed to create builder config" << std::endl;
        return;
    }
    
    // Create BuildOptions with multiple limits set
    BuildOptions options;
    options.workspace = 4096.0;      // 4 GB in MB
    options.tacticDRAM = 8192.0;     // 8 GB in MB
    options.tacticSharedMem = 48.0;  // 48 KB
    
    // Apply memory pool limits
    samplesCommon::setMemoryPoolLimits(*config, options);
    
    // Verify all limits were set correctly
    size_t workspaceLimit = config->getMemoryPoolLimit(MemoryPoolType::kWORKSPACE);
    size_t tacticDramLimit = config->getMemoryPoolLimit(MemoryPoolType::kTACTIC_DRAM);
    size_t tacticSharedMemLimit = config->getMemoryPoolLimit(MemoryPoolType::kTACTIC_SHARED_MEMORY);
    
    size_t expectedWorkspace = static_cast<size_t>(4096.0 * 1024 * 1024);
    size_t expectedTacticDram = static_cast<size_t>(8192.0 * 1024 * 1024);
    size_t expectedTacticSharedMem = static_cast<size_t>(48.0 * 1024);
    
    std::cout << "WORKSPACE limit: " << workspaceLimit << " bytes (expected: " << expectedWorkspace << ")" << std::endl;
    std::cout << "TACTIC_DRAM limit: " << tacticDramLimit << " bytes (expected: " << expectedTacticDram << ")" << std::endl;
    std::cout << "TACTIC_SHARED_MEMORY limit: " << tacticSharedMemLimit << " bytes (expected: " << expectedTacticSharedMem << ")" << std::endl;
    
    assert(workspaceLimit == expectedWorkspace);
    assert(tacticDramLimit == expectedTacticDram);
    assert(tacticSharedMemLimit == expectedTacticSharedMem);
    
    std::cout << "✓ All memory pool limits correctly set" << std::endl;
    
    std::cout << "Test 4 PASSED" << std::endl;
}

int main()
{
    std::cout << "========================================" << std::endl;
    std::cout << "Testing GitHub Issue #4663 Fix" << std::endl;
    std::cout << "tacticDRAM Memory Pool Limit Support" << std::endl;
    std::cout << "========================================" << std::endl;
    
    try
    {
        testBuildOptionsHasTacticDRAMField();
        testSetMemoryPoolLimitsWithTacticDRAM();
        testDefaultBehaviorWhenTacticDRAMNotSet();
        testMultipleMemoryPoolLimits();
        
        std::cout << "\n========================================" << std::endl;
        std::cout << "ALL TESTS PASSED ✓" << std::endl;
        std::cout << "========================================" << std::endl;
        
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "\n========================================" << std::endl;
        std::cerr << "TEST FAILED ✗" << std::endl;
        std::cerr << "Error: " << e.what() << std::endl;
        std::cerr << "========================================" << std::endl;
        return 1;
    }
}
