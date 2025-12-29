# 🚀 RecIS v1.1.0 Release Notes

We are excited to announce the release of **RecIS v1.1.0**. This version marks a significant milestone with the introduction of **Model Bank 1.0**, native **ROCm support**, and substantial performance optimizations for large-scale embedding tables.

---

## 🌟 Key Highlights

| Category | Description |
| --- | --- |
| **🏆 Framework** | **Model Bank 1.0** officially arrives; New **Negative Sampler** and **RTP Exporter** support. |
| **⚡ Performance** | Introduction of **Auto-resizing Hash Tables** and **Fused AdamW TF** CUDA operations. |
| **🌐 Compatibility** | Expanded hardware support for **AMD ROCm**; Fixed non-NVIDIA device kernel launches. |
| **🛡️ Robustness** | Improved multi-node synchronization and robust handling for empty tensor edge cases. |

---

## 📝 Detailed Changelog

### Bug Fixes

* **checkpoint:** fix mos version format, update use openlm api
* **checkpoint:** refine torch_rank_weights_embs_table_multi_shard.json format
* **checkpoint:** walk around save bug, deal with xpfs model path
* **embedding:** fix empty kernel launch in non-nvidia device
* **embedding:** fix insert when size == 1
* **framework:** add an option for algo_config  for export
* **framework:** fix bugs of invalid index, grad accumulation; add clear child feat
* **framework:** fix eval in trainer
* **framework:** fix fg && exporter bugs
* **framework:** fix load extra info not in ckpt
* **framework:** fix loss backward
* **framework:** fix some bug of model bank
* **framework:** fix window io failover
* **framework:** reset io state when start another epoch
* **io:** fix batch_convert row_splits when dataset read empty data
* **io:** fix None data when window switch
* **io:** fix odps import bug
* **io:** use openstorage get_table_size directly
* **ops:** fix bug in fast atomic operations
* **ops:** fix dense_to_ragged op when check_invalid=False ([#14](https://github.com/alibaba/RecIS/issues/14))
* **ops:** fix edge cases for empty tensors and improve CUDA kernel handling
* **ops:** fix emb segment reduce mean op
* **ops:** handle empty tensor inputs in ragged ops
* **optimizer:** step add 1 should be in-place
* **serialize:** fix bug of file sync of multi node
* **serialize:** fix bug of load tensor
* **serialize:** fix bug when load by oname
* **serialize:** fix bug when tensor num < parallel num
* **tools:** fix torch_fx_tool string format


### Features

* **checkpoint:** add label for ckpt
* **checkpoint:** load dense optimizer by named_parameters
* **docs:** add model bank docs
* **embedding:** add monitor for ids/embs
* **embedding:** expose methods to retrieve child ids and embs from the coalesced hashtable; fix clear method of hashtable
* **framework,checkpoint:** change checkpointmanager to save/load hooks
* **framework:** [internal] add negative sampler
* **framework:** add exporter for rtp
* **framework:** add skip option in model bank
* **framework:** add some utility to RaggedTensor
* **framework:** add window_iter for window pipline
* **framework:** collect eval result for hooks and fix after_data bug
* **framework:** enable amp by options
* **framework:** impl-independent monitor
* **framework:** model bank 1.0
* **framework:** support filter hashtable for saver, update hook for window, fix metric
* **io:** add  adaptor filter by scene
* **io:** add new dedup option for neg sampler
* **io:** add standard fg for input features
* **ops:** add fused AdamW TF CUDA operation
* **ops:** add parse_sample_id ops
* **packaging:** support ROCm
* **serialize:** update load metric interface
* update column-io to support ROCm device


### Performance Improvements

* **embedding:** use auto-resizing hash table

---


# [1.0.0] - 2025-09-11

## 🎉 Initial Release

RecIS (Recommendation Intelligence System) v1.0.0 is now officially released! This is a unified architecture deep learning framework designed specifically for ultra-large-scale sparse models, built on the PyTorch open-source ecosystem. It has been widely used in Alibaba advertising, recommendation, searching and other scenarios.

## ✨ New Features

## Core Architecture

- **ColumnIO**: Data Reading
  - Supports distributed sharded data reading
  - Completes simple feature pre-computation during the reading phase
  - Assembles samples into Torch Tensors and provides data prefetching functionality
  
- **Feature Engine**: Feature Processing
  - Provides feature engineering and feature transformation processing capabilities, including Hash / Mod / Bucketize, etc.
  - Supports automatic operator fusion optimization strategies
  
- **Embedding Engine**: Embedding Management and Computing
  - Provides conflict-free, scalable KV storage embedding tables
  - Provides multi-table fusion optimization capabilities for better memory access performance
  - Supports feature elimination and admission strategies
  
- **Saver**: Parameter Saving and Loading
  - Provides sparse parameter storage and delivery capabilities in SafeTensors standard format

- **Pipelines**: Training Process Orchestration
  - Connects the above components and encapsulates training processes
  - Supports complex training workflows such as multi-stage (training/testing interleaved) and multi-objective computation

## 🛠️ Installation & Compatibility

## System Requirements
- **Python**: 3.10+
- **PyTorch**: 2.4+
- **CUDA**: 12.4

## Installation Methods
- **Docker Installation**: Pre-built Docker images for PyTorch 2.4.0/2.5.1/2.6.0
- **Source Installation**: Complete build system with CMake and setuptools

## Dependencies
- `torch>=2.4`
- `accelerate==0.29.2`
- `simple-parsing`
- `pyarrow` (for ORC support)

## 📚 Documentation

- Complete English and Chinese documentation
- Quick start tutorials with CTR model examples
- Comprehensive API reference
- Installation guides for different environments
- FAQ and troubleshooting guides

## 📦 Package Structure

- **Core Library**: `recis/` - Main framework code
- **C++ Extensions**: `csrc/` - High-performance C++ implementations
- **Documentation**: `docs/` - Comprehensive documentation in RST format
- **Examples**: `examples/` - Practical usage examples
- **Tools**: `tools/` - Data conversion and utility tools
- **Tests**: `tests/` - Comprehensive test suite

## 🚀 Key Optimizations

## Efficient Dynamic Embedding

The RecIS framework implements efficient dynamic embedding (HashTable) through a two-level storage architecture:

- **IDMap**: Serves as first-level storage, using feature ID as key and Offset as value
- **EmbeddingBlocks**: 
  - Serves as second-level storage, continuous sharded memory blocks for storing embedding parameters and optimizer states
  - Supports dynamic sharding with flexible expansion capabilities
- **Flexible Hardware Adaptation Strategy**: Supports both GPU and CPU placement for IDMap and EmbeddingBlocks

## Distributed Optimization

- **Parameter Aggregation and Sharding**: 
  - During model creation phase, merges parameter tables with identical properties (dimensions, initializers, etc.) into one logical table
  - Parameters are evenly distributed across compute nodes
- **Request Merging and Splitting**: 
  - During forward computation, merges requests for parameter tables with identical properties and computes sharding information with deduplication
  - Obtains embedding vectors from various compute nodes through All-to-All collective communication

## Efficient Hardware Resource Utilization

- **GPU Concurrency Optimization**: 
  - Supports feature processing operator fusion optimization, significantly reducing operator count and launch overhead
  
- **Parameter Table Fusion Optimization**: 
  - Supports merging parameter tables with identical properties, reducing feature lookup frequency, significantly decreasing operator count, and improving memory space utilization efficiency

- **Operator Implementation Optimization**: 
  - Operator implementations use vectorized memory access to improve memory utilization
  - Optimizes reduction operators through warp-level merging, reducing atomic operations and improving memory access utilization

## 🤝 Community & Support

- Open source under Apache 2.0 license
- Issue tracking and community support
- Active development by XDL Team

---

For detailed usage instructions, please refer to our [documentation](https://alibaba.github.io/RecIS/) and [quick start guide](https://alibaba.github.io/RecIS/quickstart.html).