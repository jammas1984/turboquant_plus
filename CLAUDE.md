# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is the llama.cpp repository, a C/C++ implementation for efficient LLM inference supporting various backends (CPU, CUDA, Metal, Vulkan, etc.) with focus on quantized models. The current branch (feature/turboquant-kv-cache) implements TurboQuant quantization methods and KV cache optimizations.

## Architecture

The project is organized around:
- Main llama C API in `include/llama.h`
- Implementation in `src/` directory
- Backend implementations in `ggml/src/` (CPU, CUDA, Metal, etc.)
- GGUF file format handling in `gguf-py/` and `src/llama-model-loader.cpp`
- Tools in `tools/` (server, cli, quantize, etc.)

## TurboQuant (TQ) Implementation

TurboQuant is a new quantization method introduced in this codebase. Key files:
- `ggml/src/ggml-turbo-quant.c` - Core TQ quantization kernels
- `ggml/src/ggml-quants.c` - Quantization type definitions and implementations
- CUDA/HIP/Metal implementations for TQ in respective backend directories
- New quantization types: TQ3_1S, TQ4_1S (visible in enums and GGUF constants)

## Current Branch: feature/turboquant-kv-cache

This branch focuses on:
- KV cache optimizations for TurboQuant models
- New quantization types TQ3_1S and TQ4_1S
- Enhanced Metal operations for TQ weights
- Kernel memory management improvements for MoE models

## Building

Primary build system is CMake:

```bash
cmake -B build
cmake --build build --config Release
```

Backend-specific builds:
- CUDA: `cmake -B build -DGGML_CUDA=ON`
- Metal (macOS): Enabled by default
- Vulkan: `cmake -B build -DGGML_VULKAN=ON`

## Key Commands

```bash
# Build everything
cmake --build build --config Release

# Run the main tools
./build/bin/llama-cli -m model.gguf
./build/bin/llama-server -m model.gguf --port 8080
./build/bin/llama-quantize input.gguf output.gguf 4

# Benchmark performance
./build/bin/llama-bench -m model.gguf
```

## Testing

- Unit tests in `tests/` directory
- Backend operation tests in `tests/test-backend-ops.cpp`
- Quantization tests in `tests/test-quantize-fns.cpp`

## Important Notes for Development

1. **GGUF Format**: New quantization types must be added to both C++ enums and GGUF constant definitions
2. **Kernel Safety**: Memory caps must be enforced for multi-expert MoE models (as seen in recent commits)
3. **Backend Consistency**: Quantization implementations must be consistent across all backends (CPU, CUDA, Metal, etc.)
4. **KV Cache**: Special attention to memory management when implementing KV cache optimizations

## Current Development Focus

The TurboQuant implementation aims to provide efficient quantization with 1S (1-sample) methods that maintain accuracy while improving performance. The KV cache optimizations focus on efficient memory usage for high-throughput inference scenarios.

## References

- [AGENTS.md](AGENTS.md) contains guidelines for AI-assisted development in this repository
- Build documentation in `docs/build.md`
- Server documentation in `tools/server/README.md`