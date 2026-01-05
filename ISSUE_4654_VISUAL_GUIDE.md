# Visual Guide: TensorRT Plugin Lifecycle and Issue #4654

## The Problem: What the User Expected vs Reality

### ❌ User's Expectation (WRONG)

```
Engine Build Time:
┌─────────────────────────────────────┐
│ IBuilder                            │
│  ├─ configurePlugin() [ONCE]       │  ← User put graph build here
│  │   └─ Build cuDNN graph           │
│  └─ Build engine                    │
└─────────────────────────────────────┘

Runtime (Inference):
┌─────────────────────────────────────┐
│ IExecutionContext                   │
│  └─ enqueue() [MANY TIMES]          │
│      └─ Execute graph               │  ← Expected to just execute
└─────────────────────────────────────┘
```

### ✅ Actual Behavior (REALITY)

```
Engine Build Time:
┌─────────────────────────────────────┐
│ IBuilder                            │
│  ├─ configurePlugin() [MULTIPLE]   │  ← Called during profiling
│  │   └─ Build cuDNN graph           │
│  └─ Build engine                    │
└─────────────────────────────────────┘

Runtime (Inference):
┌─────────────────────────────────────┐
│ IExecutionContext                   │
│  ├─ setInputShape()                 │
│  │   └─ configurePlugin() [AGAIN!] │  ← Called again at runtime!
│  │       └─ Build cuDNN graph       │  ← EXPENSIVE! Rebuilds every time!
│  │                                   │
│  ├─ enqueue() [MANY TIMES]          │
│  │   └─ Execute graph               │
│  │                                   │
│  ├─ setInputShape() [shape change]  │
│  │   └─ configurePlugin() [AGAIN!] │  ← Called again!
│  │       └─ Build cuDNN graph       │  ← EXPENSIVE!
│  │                                   │
│  └─ enqueue() [MANY TIMES]          │
│      └─ Execute graph               │
└─────────────────────────────────────┘
```

**Result**: Graph is rebuilt repeatedly, causing severe performance degradation!

---

## Solution 1: Add Caching (IPluginV2DynamicExt)

### Before Fix (Slow)

```cpp
void configurePlugin(...) {
    // Called every time shape changes
    graph_ptr_ = create_sdpa_forward_graph(...);  // ← EXPENSIVE!
    graph_ptr_->build(...);                       // ← VERY EXPENSIVE!
}

int32_t enqueue(...) {
    graph_ptr_->execute(...);  // Fast
}
```

**Timeline**:
```
Time →
│
├─ configurePlugin() ████████ (100ms - graph build)
├─ enqueue() █ (1ms)
├─ enqueue() █ (1ms)
├─ setInputShape()
├─ configurePlugin() ████████ (100ms - REBUILD!)  ← PROBLEM!
├─ enqueue() █ (1ms)
├─ enqueue() █ (1ms)
└─ ...
```

### After Fix (Fast)

```cpp
struct GraphConfig {
    int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    bool operator==(const GraphConfig& o) const { /* compare */ }
};

GraphConfig current_config_;
bool graph_initialized_ = false;

void configurePlugin(...) {
    GraphConfig new_config = extract_config(...);
    
    // Only rebuild if config changed
    if (!graph_initialized_ || current_config_ != new_config) {
        graph_ptr_ = create_sdpa_forward_graph(...);  // ← Build once
        graph_ptr_->build(...);
        current_config_ = new_config;
        graph_initialized_ = true;
    }
    // else: reuse existing graph ← FAST!
}
```

**Timeline**:
```
Time →
│
├─ configurePlugin() ████████ (100ms - graph build)
├─ enqueue() █ (1ms)
├─ enqueue() █ (1ms)
├─ setInputShape()
├─ configurePlugin() (0.01ms - cached!)  ← FIXED!
├─ enqueue() █ (1ms)
├─ enqueue() █ (1ms)
└─ ...
```

---

## Solution 2: Use IPluginV3 (Proper Architecture)

### IPluginV2DynamicExt Lifecycle (Old API)

```
┌──────────────────────────────────────────────────────────────┐
│                        BUILD PHASE                           │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Constructor()                                               │
│      ↓                                                       │
│  configurePlugin() [min/max bounds]  ← Called multiple      │
│      ↓                                  times for profiling  │
│  getWorkspaceSize()                                          │
│      ↓                                                       │
│  [TensorRT profiles and builds engine]                      │
│                                                              │
└──────────────────────────────────────────────────────────────┘
                         ↓
┌──────────────────────────────────────────────────────────────┐
│                      RUNTIME PHASE                           │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  setInputShape() / setOptimizationProfile()                  │
│      ↓                                                       │
│  configurePlugin() [concrete dims]  ← Called AGAIN!         │
│      ↓                                 ⚠️ PROBLEM HERE!      │
│  enqueue() ──┐                                               │
│      ↑       │                                               │
│      └───────┘ [loop]                                        │
│                                                              │
│  setInputShape() [shape change]                              │
│      ↓                                                       │
│  configurePlugin() [new dims]  ← Called AGAIN!              │
│      ↓                            ⚠️ PROBLEM HERE!           │
│  enqueue() ──┐                                               │
│      ↑       │                                               │
│      └───────┘ [loop]                                        │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### IPluginV3 Lifecycle (New API - Recommended)

```
┌──────────────────────────────────────────────────────────────┐
│                        BUILD PHASE                           │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  Constructor()                                               │
│      ↓                                                       │
│  IPluginV3OneBuild::configurePlugin() [min/max/opt bounds]  │
│      ↓                                                       │
│      └─→ Validate formats only                              │
│          Do NOT build expensive resources                    │
│      ↓                                                       │
│  supportsFormatCombination()                                 │
│      ↓                                                       │
│  getWorkspaceSize()                                          │
│      ↓                                                       │
│  [TensorRT profiles and builds engine]                      │
│                                                              │
└──────────────────────────────────────────────────────────────┘
                         ↓
┌──────────────────────────────────────────────────────────────┐
│                      RUNTIME PHASE                           │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  attachToContext(IPluginResourceContext*)                    │
│      ↓                                                       │
│      └─→ Create per-context resources                       │
│          (cuDNN handles, cuBLAS handles, etc.)               │
│      ↓                                                       │
│  IPluginV3OneRuntime::onShapeChange() [concrete dims]       │
│      ↓                                                       │
│      └─→ ✅ Build expensive resources HERE!                 │
│          (cuDNN graphs, kernels, etc.)                       │
│      ↓                                                       │
│  enqueue() ──┐                                               │
│      ↑       │                                               │
│      └───────┘ [loop - fast execution]                      │
│                                                              │
│  setInputShape() [shape change]                              │
│      ↓                                                       │
│  onShapeChange() [new dims]                                  │
│      ↓                                                       │
│      └─→ Rebuild resources if needed (with caching)         │
│      ↓                                                       │
│  enqueue() ──┐                                               │
│      ↑       │                                               │
│      └───────┘ [loop]                                        │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## Comparison: Where to Put Expensive Initialization

### ❌ WRONG: In configurePlugin() without caching (IPluginV2DynamicExt)

```
┌─────────────────────────────────────────────────────────────┐
│ configurePlugin()                                           │
│  ├─ Extract dimensions                                      │
│  ├─ Create cuDNN handle                                     │
│  ├─ Build cuDNN graph ████████████ (EXPENSIVE!)            │
│  └─ Allocate output tensor                                  │
└─────────────────────────────────────────────────────────────┘
         ↓
    Called at runtime on every shape change!
         ↓
    ⚠️ PERFORMANCE PROBLEM!
```

### ✅ CORRECT: With caching (IPluginV2DynamicExt)

```
┌─────────────────────────────────────────────────────────────┐
│ configurePlugin()                                           │
│  ├─ Extract dimensions                                      │
│  ├─ Compare with cached config                             │
│  ├─ if (config_changed) {                                   │
│  │    ├─ Create cuDNN handle                                │
│  │    ├─ Build cuDNN graph ████████████ (EXPENSIVE!)       │
│  │    └─ Cache config                                       │
│  │  }                                                        │
│  └─ else { /* reuse cached graph - FAST! */ }              │
└─────────────────────────────────────────────────────────────┘
         ↓
    Called at runtime but skips expensive work!
         ↓
    ✅ PERFORMANCE GOOD!
```

### ✅ BEST: Use IPluginV3 with proper separation

```
┌─────────────────────────────────────────────────────────────┐
│ IPluginV3OneBuild::configurePlugin() [BUILD PHASE]         │
│  ├─ Validate formats                                        │
│  ├─ Store configuration                                     │
│  └─ Return (FAST!)                                          │
└─────────────────────────────────────────────────────────────┘
         ↓
    Not called at runtime!
         ↓
┌─────────────────────────────────────────────────────────────┐
│ IPluginV3OneRuntime::onShapeChange() [RUNTIME PHASE]       │
│  ├─ Extract concrete dimensions                             │
│  ├─ if (!graph_built_) {                                    │
│  │    ├─ Create cuDNN handle                                │
│  │    ├─ Build cuDNN graph ████████████ (EXPENSIVE!)       │
│  │    └─ graph_built_ = true                                │
│  │  }                                                        │
│  └─ else { /* already built - FAST! */ }                   │
└─────────────────────────────────────────────────────────────┘
         ↓
    Called only when shapes change, with caching!
         ↓
    ✅ PERFORMANCE EXCELLENT!
```

---

## Memory Management Patterns

### Pattern 1: Shape-Dependent Resources

```
Configuration A (batch=1, seq=128):
┌──────────────────────────────────┐
│ configurePlugin() / onShapeChange│
│  ├─ Build graph for [1, 128]     │
│  └─ Allocate output: 1*128*D     │
└──────────────────────────────────┘
         ↓
    [Multiple enqueue() calls]
         ↓
Configuration B (batch=2, seq=256):
┌──────────────────────────────────┐
│ configurePlugin() / onShapeChange│
│  ├─ Detect config change          │
│  ├─ Free old output buffer        │
│  ├─ Build graph for [2, 256]     │
│  └─ Allocate output: 2*256*D     │
└──────────────────────────────────┘
         ↓
    [Multiple enqueue() calls]
```

### Pattern 2: Per-Context Resources (IPluginV3)

```
Execution Context 1:
┌──────────────────────────────────┐
│ attachToContext(ctx1)            │
│  └─ Create cuDNN handle #1       │
└──────────────────────────────────┘
         ↓
┌──────────────────────────────────┐
│ onShapeChange()                  │
│  └─ Build graph (shared)         │
└──────────────────────────────────┘
         ↓
    [enqueue() with handle #1]

Execution Context 2:
┌──────────────────────────────────┐
│ attachToContext(ctx2)            │
│  └─ Create cuDNN handle #2       │
└──────────────────────────────────┘
         ↓
┌──────────────────────────────────┐
│ onShapeChange()                  │
│  └─ Reuse graph (shared)         │
└──────────────────────────────────┘
         ↓
    [enqueue() with handle #2]
```

---

## Performance Impact Visualization

### Before Fix

```
Time spent per inference (with shape changes):

configurePlugin() ████████████████████████████████ 100ms
enqueue()         █ 1ms
enqueue()         █ 1ms
[shape change]
configurePlugin() ████████████████████████████████ 100ms  ← WASTED!
enqueue()         █ 1ms
enqueue()         █ 1ms

Total for 4 inferences: 204ms
Overhead: 200ms (98% wasted!)
```

### After Fix

```
Time spent per inference (with shape changes):

configurePlugin() ████████████████████████████████ 100ms
enqueue()         █ 1ms
enqueue()         █ 1ms
[shape change]
configurePlugin() (cached - 0.01ms)
enqueue()         █ 1ms
enqueue()         █ 1ms

Total for 4 inferences: 104ms
Overhead: 0.01ms (0.01% - excellent!)
```

**Performance Improvement**: ~2x faster (or more with frequent shape changes!)

---

## Summary Checklist

### For IPluginV2DynamicExt Users:

- [ ] Understand that `configurePlugin()` is called at runtime
- [ ] Add caching to prevent redundant expensive operations
- [ ] Compare current config with new config before rebuilding
- [ ] Free old resources before allocating new ones
- [ ] Test with multiple shape changes to verify caching works

### For IPluginV3 Users:

- [ ] Use `configurePlugin()` only for validation (build phase)
- [ ] Use `onShapeChange()` for expensive initialization (runtime)
- [ ] Use `attachToContext()` for per-context resources
- [ ] Add caching in `onShapeChange()` if shapes can change
- [ ] Test with multiple execution contexts

### General Best Practices:

- [ ] Profile your plugin to identify bottlenecks
- [ ] Add logging to track when methods are called
- [ ] Verify graph is built only when necessary
- [ ] Test with dynamic shapes and multiple contexts
- [ ] Read the TensorRT documentation carefully!

---

## Key Insight

The fundamental misunderstanding in Issue #4654 was:

> **"I thought `configurePlugin()` was called once during engine build, but it's actually called multiple times during runtime when shapes change!"**

This is a **common mistake** that leads to severe performance problems. The solution is to either:

1. **Add caching** to skip redundant work (quick fix)
2. **Use IPluginV3** with proper lifecycle separation (best practice)

Both approaches ensure expensive initialization happens only once per unique configuration, not on every shape change!
