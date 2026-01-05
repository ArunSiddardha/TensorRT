# GitHub Issue #4654 - Summary and Fix

## Issue Title
`configurePlugin` is called repeatedly for BF16 SDPA plugin — how to run initialization graph only once?

## Problem Statement

The user implemented a TensorRT plugin for SDPA (Scaled Dot-Product Attention) with BF16 input/output and placed graph construction logic inside `configurePlugin()`, expecting it to be called only once during engine build time. However, they discovered that:

1. `configurePlugin()` is invoked **every time the model executes**
2. This causes the plugin to rebuild the cuDNN graph repeatedly
3. This results in significant performance overhead

## Root Cause

**Misunderstanding of TensorRT Plugin Lifecycle**

According to TensorRT documentation (`include/NvInferRuntime.h`, lines 481-515):

> `configurePlugin()` can be called **multiple times in both the build and execution phases**.

### When `configurePlugin()` is Called:

**Build Phase:**
- During engine creation by `IBuilder`
- When plugin is prepared for profiling
- With min/max dimensions from optimization profiles

**Execution Phase (Runtime):**
- During engine creation by `IBuilder` (once per profile with kOPT dimensions)
- **By `IExecutionContext` during runtime** when:
  - Batch size changes (if `hasImplicitBatchDimension()` returns true)
  - Optimization profile changes via `setOptimizationProfileAsync()`
  - Input shape changes via `setInputShape()`

⚠️ **Critical Warning from Documentation:**
> "Performance bottlenecks of configurePlugin won't show up during engine building but will be visible during execution after calling functions that trigger layer resource updates."

This is exactly what the user experienced!

## Solution Overview

There are three approaches to fix this issue:

### 1. **Add Caching Logic (Quick Fix for IPluginV2DynamicExt)**

Add a configuration cache to prevent redundant graph builds:

```cpp
struct GraphConfig {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    bool operator==(const GraphConfig& other) const { /* compare all fields */ }
};

GraphConfig current_config_;
bool graph_initialized_ = false;

void configurePlugin(...) {
    GraphConfig new_config = extract_config_from_inputs(...);
    
    // Only rebuild if config changed
    if (!graph_initialized_ || current_config_ != new_config) {
        // Build graph
        graph_ptr_ = create_sdpa_forward_graph(...);
        graph_ptr_->build(...);
        current_config_ = new_config;
        graph_initialized_ = true;
    }
    // else: reuse existing graph
}
```

**Pros:**
- Minimal code changes
- Immediate fix for performance issue
- Works with existing IPluginV2DynamicExt API

**Cons:**
- Still calls `configurePlugin()` repeatedly (but skips expensive work)
- Not the "proper" architectural solution

### 2. **Migrate to IPluginV3 with `onShapeChange()` (Recommended)**

Use the newer IPluginV3 API which properly separates build-time and runtime concerns:

```cpp
class SdpaCudnnV3 : public IPluginV3,
                    public IPluginV3OneBuild,
                    public IPluginV3OneRuntime {
    
    // Build-time configuration (called during profiling)
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, ...) override {
        // Store configuration, validate formats
        // Do NOT build graph here
        return 0;
    }
    
    // Runtime initialization (called when shapes are finalized)
    int32_t onShapeChange(PluginTensorDesc const* in, ...) override {
        // Build graph HERE with concrete dimensions
        if (!graph_built_) {
            graph_ptr_ = create_sdpa_forward_graph(...);
            graph_ptr_->build(...);
            graph_built_ = true;
        }
        return 0;
    }
    
    // Per-context resources
    IPluginV3* attachToContext(IPluginResourceContext* context) override {
        auto* clone = new SdpaCudnnV3(*this);
        clone->cudnn_handle_ptr_ = create_cudnn_handle();
        return clone;
    }
};
```

**Pros:**
- Proper architectural separation of concerns
- `onShapeChange()` is designed for runtime initialization
- Better support for multiple execution contexts
- Future-proof (IPluginV3 is the current API)

**Cons:**
- Requires more code changes
- Need to implement additional IPluginV3 interfaces

### 3. **Use `attachToContext()` for Per-Context Resources**

For resources that should be unique per execution context (like cuDNN handles), use `attachToContext()`:

```cpp
IPluginV3* attachToContext(IPluginResourceContext* context) override {
    auto* clone = new SdpaCudnnV3(*this);
    // Each execution context gets its own cuDNN handle
    clone->cudnn_handle_ptr_ = create_cudnn_handle();
    return clone;
}
```

## Recommended Implementation Path

### Short-term (Immediate Fix):
1. Implement **Solution 1** (caching) to fix the performance issue
2. Add logging to verify graph is built only when configuration changes
3. Profile to confirm overhead is eliminated

### Long-term (Best Practice):
1. Migrate to **Solution 2** (IPluginV3 API)
2. Use `configurePlugin()` for build-time validation only
3. Use `onShapeChange()` for runtime initialization
4. Use `attachToContext()` for per-context resources

## Key Takeaways

1. ❌ **Wrong Assumption**: `configurePlugin()` is called once during engine build
2. ✅ **Reality**: `configurePlugin()` is called multiple times during both build AND runtime
3. 🎯 **Solution**: Add caching or use `onShapeChange()` for runtime initialization
4. 📚 **Lesson**: Always read the API documentation carefully - the behavior is documented!

## Testing Recommendations

1. **Add Debug Logging**:
   ```cpp
   int configure_call_count_ = 0;
   void configurePlugin(...) {
       LINFO("configurePlugin called (call #%d)", ++configure_call_count_);
       // ... rest of implementation
   }
   ```

2. **Profile Graph Build Time**:
   - Measure time spent in `graph_ptr_->build()`
   - Verify it's called only once (or only when config changes)

3. **Test Multiple Scenarios**:
   - Fixed batch size and sequence length
   - Dynamic batch sizes
   - Multiple optimization profiles
   - Multiple execution contexts

4. **Verify Correctness**:
   - Ensure output accuracy is unchanged
   - Test with various input shapes
   - Validate memory usage is reasonable

## Files Created

1. **ISSUE_4654_SOLUTION.md** - Detailed solution with code examples
2. **ISSUE_4654_EXAMPLE_FIX.cpp** - Complete working example with caching
3. **ISSUE_4654_SUMMARY.md** - This summary document

## References

- TensorRT Plugin API: `/vercel/sandbox/include/NvInferRuntime.h`
- IPluginV2DynamicExt: Lines 476-575
- IPluginV3OneBuild: Lines 896-1045
- IPluginV3OneRuntime: Lines 1103-1253
- Example Plugin: `/vercel/sandbox/plugin/bertQKVToContextPlugin/qkvToContextPlugin.cpp`

## Conclusion

The issue is caused by a common misunderstanding of the TensorRT plugin lifecycle. The `configurePlugin()` method is **not** a one-time initialization function - it's called repeatedly during runtime when input shapes change. The solution is to either:

1. Add caching to skip redundant work (quick fix)
2. Migrate to IPluginV3 and use `onShapeChange()` (proper fix)

Both approaches will eliminate the performance overhead of rebuilding the cuDNN graph on every execution.
