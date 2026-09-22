# RecIS v1.2.18 Release Notes

RecIS 1.2.18 adds GPU shard sampling, operator profiling, automatic timeline
collection, two-stage dense-forward pipelining, grouped sparse-gradient
aggregation, row-wise sparse Adagrad, and optional debuginfo wheels. It also
improves checkpoint compatibility, DDP bucket-view handling, iterator cleanup,
and NVIDIA/ROCm build compatibility.

The public build uses column-io 0.3.0 and public dependency sources. Model
checkpointing uses filesystem paths, and the repository does not require
private Python packages or private submodules.

---

# 🚀 RecIS v1.2.0 Release Notes

We are excited to announce the release of **RecIS v1.2.0**. This version brings **offline server** support, **MFU/MFU metrics** monitoring, **sparse Adagrad** optimizer, **trace writer v2**, and syncs **column-io 0.3.0** with comprehensive open-source cleanup.

---

## 🌟 Key Highlights

| Category | Description |
| --- | --- |
| **🏆 Framework** | **Offline Server** support; **Trace Writer v2**; **Sparse Adagrad** optimizer; **MFU metrics** monitoring. |
| **⚡ Performance** | Optimized checkpoint save latency; Removed useless unique in grad worker mean. |
| **🔧 Open-Source** | Synced **column-io 0.3.0**; Fixed INTERNAL_VERSION conditional compilation; Removed internal submodule dependencies; Fixed `from_list_string` empty array bug. |
| **🌐 Compatibility** | Support build on multiple Python 3.x versions; Python 3.13 compatibility fixes. |

---

## 📝 Detailed Changelog

### Features

* **ci:** parallelize twine upload (xargs -P 8) and fail-fast in yuque docs
* **ci:** recis ppu whl rename from [ppu] to [cuppu], same with column-io
* **embedding:** add custom combiner registry
* **embedding:** embedding engine add insert api
* **embedding:** EmbeddingEngine no_reduce returns post-a2a embedding
* **embedding:** enable pinned memory for cpu hashtable
* **embedding:** support fp16 & bf16 in constant generator.
* **feature_engine,ops,framework,embedding:** add topk & ragged index functions.
* **framework:** add flops_metric in monitor by profiler
* **framework:** add mos metric report and mean metric ops
* **framework:** add stateful point type metric_sticky
* **framework:** Align checkpoint management with openlm_hub standards
* **framework:** enable export without sparse
* **framework:** impl sparse adagrad optimizer
* **framework:** model bank load tf convert dense pkl
* **framework:** offline_server支持更多的返回类型
* **framework:** python3.13移除cgi修复及微调metric采集逻辑
* **framework:** support build logic on multiple py3.x version
* **framework:** support offline server in recis
* **framework:** supports MFU metrics (either auto-calc or manually configured)
* **framework:** trace_writer v2
* **framework:** 统一管理版本名称 & ⚠️(breaking) 切换fslib模块的默认编译标准为abi=1
* **framework:** update cmake to gt 3.28
* **framework:** upgrade fslib & open alog.
* **framework:** upgrade fslib to singleton version
* **io:** add compress flag for _indicator handling
* **io:** adapted to old column_io version
* **io:** ComboOdpsDataset
* **io:** create trace partition via tunnel when supported
* **io:** support user-defined tensor modules in dataset base
* **io:** Trace hook compatibility with multi-cloud clusters
* **io:** Trace hook compatibility with specical clusters
* **ops:** add compute real length op
* **ops:** add fused djb2hash and sdbmhash op
* **ops:** add multi hash ops for feature engine
* **ops:** add weight decay for adagrad, enable grad norm tool
* **ops:** support ppu170 sdk.
* **ops,framework:** add mask op, update fg for search
* **serialize:** support save and load model without sparse

### Bug Fixes

* **checkpoint:** add storage prefix while update mos uri with xpfs.
* **checkpoint:** fix bug about load optim when use accelerate
* **checkpoint:** fix bug of checkpointreader slowly
* **embedding:** prevent CG probe index wraparound
* **embedding:** remove duplicate ids & keep first while loading.
* **embedding,serialize:** fix nan values during checkpoint loading
* **framework:** accelerator will warp named_optimizer to accelearte_optimizer
* **framework:** correct file system checks for checkpoint retrieval
* **framework:** create new version for model_export
* **framework:** fix bug of grad accumulate
* **framework:** fix bug when path not exists
* **framework:** fix peak FLOPS for gpu cards
* **framework:** fix RTP torch_fx_tool typo bug
* **framework:** log_writer compile error in higher gcc version
* **framework:** refine logger hook and fix mos import
* **framework:** sync after save
* **framework:** update search RTP export_torch_fx_tool
* **io:** do not save io state for odps window io
* **io:** fix bug of cannot append to ec file
* **io:** io_state is saved along with the checkpoint
* **io:** remove lock and mp
* **io:** return lake window end state
* **ops:** fix 3D cutoff bounds check
* **ops:** fix build issue in rocm
* **ops:** fix launch failure of cutoff
* **ops:** fix runtime dispatch in segment_reduce forward/backward, segment_mean, ragged_tile_backward for FP16/BFloat16 support
* **serialize:** fix issue of slow loading
* **serialize:** read json file after writing done
* **framework:** do not report MOS metrics for checkpoints that have already been deleted

### Performance Improvements

* **framework,serialize:** optimize checkpoint save latency
* **ops,embedding:** rm grad worker mean useless unique && useless item in gen_segment_ids

### Documentation

* **docs:** add note abput using output_dir in model_bank
* **docs:** add notable work based on RecIS

### Build

* **build:** update middle version
* **ci:** fix package version for amd

### Open-Source Cleanup

* **column-io:** Sync column-io 0.3.0 from internal master with open-source cleanup
* **column-io:** Fix INTERNAL_VERSION conditional compilation (py_interface, dataset_impl, arrow_reader links)
* **column-io:** Fix cmake URLs to use GitHub public links (rapidjson, protobuf, googletest, zlib)
* **column-io:** Clean up internal references (ODPS endpoints, internal paths, kmonitor dependencies)
* **column-io:** Fix `from_list_string` empty array bug (prevent `all([])` returning True)
* **column-io:** Remove hardcoded Alibaba Cloud AccessKey from integration tests
* **column-io:** Replace hardcoded ODPS paths with environment variables
* **framework:** Remove internal submodule `torch_fx_tool` and conditionalize import
* **framework:** Conditionalize `openlm_hub` import in `mos.py`
* **ci:** Remove `.aoneci/` directory

---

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
