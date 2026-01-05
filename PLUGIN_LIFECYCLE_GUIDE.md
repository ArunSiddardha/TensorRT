# TensorRT Plugin Lifecycle Guide

A quick reference for understanding when plugin methods are called and what they should do.

## IPluginV2DynamicExt Lifecycle

### Constructor
**When Called**: When plugin is created (deserialization or network construction)  
**Purpose**: Initialize plugin state, store configuration parameters  
**What to Do**: 
- Store plugin parameters
- Initialize member variables
- Do NOT allocate GPU resources

### `configurePlugin()`
**When Called**: 
- ❌ **NOT** just once during build!
- ✅ Multiple times during **build phase** (profiling with min/max bounds)
- ✅ Multiple times during **execution phase** (runtime when shapes change)

**Triggers During Execution**:
- Batch size changes (if `hasImplicitBatchDimension()` returns true)
- Optimization profile changes (`setOptimizationProfileAsync()`)
- Input shape changes (`setInputShape()`)

**Purpose**: Configure plugin for specific input/output formats and dimensions  
**What to Do**:
- Validate input/output formats and dimensions
- Store configuration for later use
- ⚠️ **Add caching** to avoid redundant expensive operations
- ⚠️ **Do NOT** assume this is called only once!

**Performance Warning**: Bottlenecks here will show up during execution!

### `getWorkspaceSize()`
**When Called**: After `configurePlugin()`, possibly during execution  
**Purpose**: Return workspace memory size needed  
**What to Do**: Calculate and return workspace size based on current configuration

### `enqueue()`
**When Called**: Every inference execution  
**Purpose**: Execute the plugin operation  
**What to Do**:
- Perform the actual computation
- Use provided workspace
- Launch CUDA kernels
- Return 0 for success, non-zero for failure

### `clone()`
**When Called**: When plugin needs to be duplicated  
**Purpose**: Create a copy of the plugin  
**What to Do**: Deep copy all plugin state

### Destructor
**When Called**: When plugin is destroyed  
**Purpose**: Clean up resources  
**What to Do**: Free all allocated resources (GPU memory, handles, etc.)

---

## IPluginV3 Lifecycle (Recommended)

### IPluginV3OneBuild Interface (Build Phase)

#### `configurePlugin()`
**When Called**: During build phase only (profiling)  
**Purpose**: Validate formats and store configuration  
**What to Do**:
- Validate input/output formats
- Store configuration parameters
- ⚠️ **Do NOT build expensive resources here**
- This is called with min/max/opt bounds, not concrete dimensions

#### `supportsFormatCombination()`
**When Called**: During build phase to query format support  
**Purpose**: Tell TensorRT which format combinations are supported  
**What to Do**: Return true if the format combination is supported

#### `getWorkspaceSize()`
**When Called**: After `configurePlugin()`  
**Purpose**: Return workspace size  
**What to Do**: Calculate workspace based on configuration

### IPluginV3OneRuntime Interface (Runtime Phase)

#### `onShapeChange()`
**When Called**: 
- During build: Once per profile (with kOPT dimensions)
- During execution: When shapes change (profile change, input shape change)

**Purpose**: Initialize plugin for specific concrete dimensions  
**What to Do**:
- ✅ **Build expensive resources HERE** (graphs, kernels, etc.)
- Allocate shape-dependent resources
- This is the right place for one-time initialization per shape

**Performance Note**: This is timing-critical during execution but not during build

#### `enqueue()`
**When Called**: Every inference execution  
**Purpose**: Execute the plugin operation  
**What to Do**: Same as IPluginV2DynamicExt

#### `attachToContext()`
**When Called**: When plugin is attached to an execution context  
**Purpose**: Create per-context resources  
**What to Do**:
- Clone the plugin
- Allocate per-context resources (e.g., cuDNN handles, cuBLAS handles)
- Each execution context gets its own copy

#### `getFieldsToSerialize()`
**When Called**: During serialization  
**Purpose**: Return plugin fields to serialize  
**What to Do**: Return PluginFieldCollection with data to save

---

## Common Patterns and Best Practices

### Pattern 1: Expensive One-Time Initialization (IPluginV2DynamicExt)

```cpp
class MyPlugin : public IPluginV2DynamicExt {
private:
    struct Config {
        int64_t dim1, dim2, dim3;
        bool operator==(const Config& o) const { return dim1==o.dim1 && dim2==o.dim2 && dim3==o.dim3; }
    };
    Config current_config_;
    bool initialized_ = false;
    ExpensiveResource* resource_ = nullptr;

public:
    void configurePlugin(...) override {
        Config new_config = extract_config(...);
        
        // Only rebuild if config changed
        if (!initialized_ || current_config_ != new_config) {
            if (resource_) delete resource_;
            resource_ = new ExpensiveResource(new_config);
            current_config_ = new_config;
            initialized_ = true;
        }
    }
};
```

### Pattern 2: Proper Separation with IPluginV3

```cpp
class MyPluginV3 : public IPluginV3, 
                   public IPluginV3OneBuild,
                   public IPluginV3OneRuntime {
private:
    ExpensiveResource* resource_ = nullptr;
    bool resource_built_ = false;

public:
    // Build phase - just validate
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, ...) override {
        // Validate formats, store config
        // Do NOT build expensive resources
        return 0;
    }
    
    // Runtime phase - build resources
    int32_t onShapeChange(PluginTensorDesc const* in, ...) override {
        if (!resource_built_) {
            resource_ = new ExpensiveResource(extract_concrete_dims(in));
            resource_built_ = true;
        }
        return 0;
    }
    
    // Per-context resources
    IPluginV3* attachToContext(IPluginResourceContext* ctx) override {
        auto* clone = new MyPluginV3(*this);
        clone->context_handle_ = create_context_handle();
        return clone;
    }
};
```

### Pattern 3: Resource Management

```cpp
class MyPlugin {
private:
    void* gpu_buffer_ = nullptr;
    size_t buffer_size_ = 0;
    cudnnHandle_t cudnn_handle_ = nullptr;

public:
    void allocateResources(size_t size) {
        // Free old resources if size changed
        if (buffer_size_ != size && gpu_buffer_) {
            cudaFree(gpu_buffer_);
            gpu_buffer_ = nullptr;
        }
        
        // Allocate new resources
        if (!gpu_buffer_) {
            buffer_size_ = size;
            cudaMalloc(&gpu_buffer_, buffer_size_);
        }
        
        // Create handle if needed
        if (!cudnn_handle_) {
            cudnnCreate(&cudnn_handle_);
        }
    }
    
    ~MyPlugin() {
        if (gpu_buffer_) cudaFree(gpu_buffer_);
        if (cudnn_handle_) cudnnDestroy(cudnn_handle_);
    }
};
```

---

## Quick Decision Tree

**Q: Where should I build my cuDNN graph / expensive resource?**

Using IPluginV2DynamicExt?
- ❌ Not in constructor (no shape info yet)
- ⚠️ In `configurePlugin()` with caching (will be called multiple times)
- ❌ Not in `enqueue()` (called every inference)

Using IPluginV3?
- ❌ Not in constructor (no shape info yet)
- ❌ Not in `configurePlugin()` (called during profiling with bounds, not concrete dims)
- ✅ **In `onShapeChange()`** (called with concrete dimensions)
- ❌ Not in `enqueue()` (called every inference)

**Q: Where should I allocate per-context resources (cuDNN handles, etc.)?**

Using IPluginV2DynamicExt?
- ⚠️ In `configurePlugin()` or constructor (shared across contexts)

Using IPluginV3?
- ✅ **In `attachToContext()`** (proper per-context isolation)

**Q: My plugin is slow during execution, what's wrong?**

Check if you're doing expensive work in:
- ❌ `configurePlugin()` without caching (called at runtime!)
- ❌ `onShapeChange()` without caching (called when shapes change!)
- ❌ `enqueue()` (called every inference!)

Solution: Add caching or move initialization to appropriate lifecycle method

---

## Common Mistakes

### ❌ Mistake 1: Assuming `configurePlugin()` is called once
```cpp
void configurePlugin(...) {
    // WRONG: This will be called multiple times!
    expensive_graph_ = build_expensive_graph();
}
```

### ✅ Fix: Add caching
```cpp
void configurePlugin(...) {
    if (!graph_built_ || config_changed) {
        expensive_graph_ = build_expensive_graph();
        graph_built_ = true;
    }
}
```

### ❌ Mistake 2: Building resources in wrong method
```cpp
// IPluginV3
int32_t configurePlugin(DynamicPluginTensorDesc const* in, ...) {
    // WRONG: This is called during profiling with min/max bounds
    resource_ = build_resource(in->desc.dims);  // dims may be -1!
}
```

### ✅ Fix: Use `onShapeChange()`
```cpp
int32_t onShapeChange(PluginTensorDesc const* in, ...) {
    // CORRECT: This has concrete dimensions
    resource_ = build_resource(in->dims);
}
```

### ❌ Mistake 3: Not cleaning up resources
```cpp
~MyPlugin() {
    // WRONG: Forgot to free GPU memory
}
```

### ✅ Fix: Proper cleanup
```cpp
~MyPlugin() {
    if (gpu_buffer_) cudaFree(gpu_buffer_);
    if (cudnn_handle_) cudnnDestroy(cudnn_handle_);
}
```

---

## Performance Checklist

- [ ] Expensive initialization is cached or in appropriate lifecycle method
- [ ] `configurePlugin()` / `onShapeChange()` are fast (< 1ms)
- [ ] `enqueue()` only does actual computation, no initialization
- [ ] Resources are allocated once per configuration, not per inference
- [ ] GPU memory is properly managed (allocated/freed)
- [ ] Per-context resources use `attachToContext()` (IPluginV3)

---

## References

- TensorRT Plugin API: `include/NvInferRuntime.h`
- Example Plugins: `plugin/bertQKVToContextPlugin/`
- Issue #4654: Example of `configurePlugin()` misunderstanding

---

## Summary

| Method | IPluginV2DynamicExt | IPluginV3 | When Called | Purpose |
|--------|---------------------|-----------|-------------|---------|
| Constructor | ✅ Init state | ✅ Init state | Plugin creation | Store config |
| `configurePlugin()` | ⚠️ Build+Runtime | ✅ Build only | Multiple times | Validate formats |
| `onShapeChange()` | N/A | ✅ Runtime | Shape changes | **Build resources** |
| `attachToContext()` | N/A | ✅ Context attach | Per context | Per-context resources |
| `enqueue()` | ✅ Every inference | ✅ Every inference | Every inference | Execute |
| Destructor | ✅ Cleanup | ✅ Cleanup | Plugin destroy | Free resources |

**Key Insight**: In IPluginV2DynamicExt, `configurePlugin()` is called at runtime. In IPluginV3, use `onShapeChange()` for runtime initialization.
