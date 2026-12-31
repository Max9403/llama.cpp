# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-host-mib N` | host RAM tier in MiB between the cache and the model files, split among the GPUs like the cache (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

`--moe-cache-host-mib` adds an LRU tier in pinned host memory between the cache and the model files, for models that do not fit in RAM. Use it with `--moe-cache-mib` or `--moe-cache-fit`. It is allocated in chunks of up to 512 MiB, in pageable memory when pinning fails, and cut to the chunks that could be allocated. A miss of the cache that the tier holds is uploaded from it without a read of the model files. A miss of both is read from the mmap'd experts into a slot of the tier, and uploaded from there. The tier takes its RAM from the page cache: direct I/O (see below) is used when the experts do not fit in the RAM that the tier leaves. Layers whose experts are already in pinned memory (`-lm none`, `-lm mlock`, `-lm dio`) or all fit in the cache do not use the tier. Large batches (prompt processing) use the tier too: an expert that the tier has is uploaded from it, an expert that is read from the model files gets an unused slot of the tier, or else the slot of an expert that the cache also has. Large batches replace no other expert. The CPU share reads the mmap'd experts.

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. With a CPU share, the device picks the misses left to the CPU and passes them to the host from within the graph; the CPU computes them while the device computes the other experts. This needs all the cached layers on one device and threads (`-t`, `-tb`) that leave at least 2 CPUs free. When other programs use all the CPUs it is much slower than the lookup on the host. This is not used with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| macOS and iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size`, `--batch-size` | A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. Where the cache keeps experts in the compute buffers while only small ubatches run (CUDA and HIP, up to 31 sequences), that memory is not lost during generation: the largest of 8192, 4096, 2048 and 1024 whose larger compute buffers take at most half of the memory left for the cache, and `--batch-size` is raised to it. A given `--batch-size` is kept and limits the ubatch. On other devices: `--batch-size` (at most 2048), when they take at most a quarter; else 1024 by the same test. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count. On an integrated GPU, where the experts and the cache share the RAM: `mmap`, when the host weights and 4 GiB more do not fit in the available RAM, or when loading them leaves less than 512 MiB, or less than a given `--moe-cache-mib`, for the cache |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, with the compute buffers that it uses, the log names the script below, which measures it. Not on an integrated GPU, and not when the host experts do not fit in the available RAM |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and it can run within the graph |
| `--moe-cache-host-mib` | Fit picks a host tier only for unlocked mmap (including `-lm auto` when it uses mmap) on GPUs with their own memory (not on integrated GPUs or Apple Silicon) when the host weights and buffers leave less than 4 GiB free. The tier gets the RAM left after the other host weights, host buffers, a 4 GiB reserve and, in `llama-server` and `llama-cli`, the prompt cache limit (`--cache-ram`, 8 GiB by default). A given size is kept and counts against the device cache budget on an integrated GPU or Apple Silicon. The log says when the experts are pinned or the RAM is short for the tier |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. On an integrated GPU also minus the host weights and buffers, but not the experts that stay in an unlocked mapping (`mmap`), as the page cache can drop them; with the CUDA backend 4 GiB of them count, so that some RAM stays free. With several devices the cache splits its size among them like the layers, by `--tensor-split` if it is given and by their free memory otherwise: the size is the largest that leaves the margin on each of them |

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Comparing fixed layers with a larger cache

Start with a working single-GPU command and an explicit CPU layer cutoff and cache size:

```bash
python3 scripts/moe-cache-tune.py --sweep-layers 2 --plan-only -- build/bin/llama-server -m model.gguf -ngl all -fit off -ncmoe 34 --moe-cache-mib 2265 --moe-cache-cpu-share 0.95 -c 2048
```

The plan reads the GGUF headers without loading the model. Each step moves the next routed layer to the host and adds the freed expert weight bytes to the cache, rounded down to whole MiB. Dense layers count toward `-ncmoe` but do not buy cache space. This keeps the estimated GPU expert budget constant, not total VRAM. Check host RAM for the last placement and leave room for KV, work buffers and alignment. Do not combine the sweep with other expert placement overrides.

Remove `--plan-only` to run two greedy generations per placement, 1024 tokens each by default (`--tokens N`). Allow at least 256 additional context positions for the prompt. The reported speed excludes loading and prompt processing. Each placement starts a fresh server with the same admission policy and input heat profile. The sweep does not record routing traces or update the profile. It writes logs and measurements in a new directory under `--out`.

## Choosing a policy for a server

Start with the cache size and CPU share you measured for the model. For example, on a machine with enough RAM for the host experts, compare these options with the same prompt and cache budget:

```bash
build/bin/llama-server -m model.gguf -ngl all -cmoe -lm dio --moe-cache-mib 6105 --moe-cache-cpu-share 0.95
```

Set environment variables on the server process before it loads the model:

- Leave `LLAMA_MOE_CACHE_ADAPTIVE` unset or set it to `0` to keep the requested split. Try `admit` when uploads limit decode speed. The CPU may then handle more misses than requested, which can change floating-point results and generated tokens.
- For a long-running server with [compatible MXFP4 experts](#sparse-expert-down-projections), try `LLAMA_MOE_CACHE_SPARSE=1` separately. Include the extra load time when comparing short runs.
- Leave timing-based balancing and CPU prefetch off while comparing policies. Use the same input profile for each run and write results to separate files.

You do not need an environment variable for the CUDA single-token scheduling optimization. With in-graph CPU sharing, the device can process cache hits and new uploads together when the requested GPU share of all selected experts is less than one expert but greater than zero. This does not change the admission policy.

## Reusing expert heat

Set `LLAMA_MOE_CACHE_PROFILE_OUT=experts.bin` for a normal run with the MoE cache enabled. On clean shutdown, the main context saves the recent use of each expert. The cache counts a selected expert once per layer per ubatch and halves its score every 128 tokens seen by that layer. Warmup copies and large batches that bypass the cache do not count.

On the next run, set `LLAMA_MOE_CACHE_PROFILE=experts.bin`. Each group loads its hottest experts first, up to its slot budget. Borrowed slots become available on the first small ubatch. The cache keeps adapting as requests arrive. With `LLAMA_MOE_CACHE_WARMUP=0`, the cache restores the scores without copying experts in advance.

Set both variables to the same file to update it on exit. Use a separate file per model and workload, with one writer per file. A profile with a different architecture, model name, layer count or expert count prevents context creation.

## Adaptive expert promotion

Set `LLAMA_MOE_CACHE_ADAPTIVE=admit` to compare each candidate with the expert it would evict. When two or more tokens in the same ubatch select an expert, it gets one extra use for this decision. Its saved heat still counts one use. The CPU computes rejected candidates unless they need a slot that another expert of the same token already uses. The CPU share can exceed the requested quota. Hits still run on the GPU.

Set `LLAMA_MOE_CACHE_ADAPTIVE=1` to also tune the split during generation. The cache tries a CPU quota up to 2.5 percentage points above or below `--moe-cache-cpu-share`. With in-graph CPU work and cache warmup, it estimates the cost of promoting an expert from the warmup upload rate and the time spent computing misses on the CPU. Without those measurements it uses the quota-based threshold.

The cache compares four 16-step windows in original, trial, trial, original order. Both trial medians must beat their paired original by more than 2% to keep the change. The cache discards a trial if the upper quartile of step times exceeds 1.5 times the lower quartile, or on Linux if other processes use more than four CPU cores on average during a window. Timing can change expert placement and floating-point results. Use `admit` for a repeatable policy without timing probes.

Both modes apply to ubatches of up to 8 tokens with a full cache, a CPU share between 0 and 1 (exclusive), and at most 64 experts selected per token. The timing trial restarts when the ubatch size changes. A synchronization covering multiple ubatches cancels the trial. Routing traces keep the fixed policy.

## Next-layer CPU prefetch

Set `LLAMA_MOE_CACHE_PREFETCH=1` to try CPU cache hints with in-graph CPU experts on GCC or Clang builds. The cache learns which layer runs next and predicts one expert that the CPU used on consecutive visits to that layer. It hints up to 16 KiB of the input projection while the current layer runs. The hints do not change routing or reserve GPU slots. Check the prediction and use counts at shutdown. Leave this off if extra memory traffic slows generation.

## Sparse expert down projections

For long-running inference with CPU experts (`-cmoe` or `-ncmoe`), set `LLAMA_MOE_CACHE_SPARSE=1` before loading with `-lm none`, `-lm dio` or `-lm mlock`. This packs eligible MXFP4 down projections in place once at load time. It does not change the GGUF or keep a second copy of the weights. Short runs may spend more time packing than they save.

The CPU skips groups of four inputs only when their quantized contribution is zero. CUDA restores normal MXFP4 order when it uploads an expert. This needs ungated squared ReLU experts, a single CUDA device with pinned host weights, and an x86 CPU with AVX-512 BW and VNNI. Unsupported weights, mmap and other backends keep their usual layout.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | on | `0`: skip preloading experts. Without a profile the cache fills whole layers, front to back |
| `LLAMA_MOE_CACHE_PROFILE` | unset | `<file>`: restore expert scores and preload hot experts |
| `LLAMA_MOE_CACHE_PROFILE_OUT` | unset | `<file>`: save expert scores when the main context closes |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `LLAMA_MOE_CACHE_ADAPTIVE` | off | `admit`: filter promotions; `1`: also tune the CPU quota and threshold during decode, see [Adaptive expert promotion](#adaptive-expert-promotion) |
| `LLAMA_MOE_CACHE_PREFETCH` | off | `1`: prefetch likely CPU expert weights, see [Next-layer CPU prefetch](#next-layer-cpu-prefetch) |
| `LLAMA_MOE_CACHE_SPARSE` | off | `1`: pack compatible MXFP4 expert down projections, see [Sparse expert down projections](#sparse-expert-down-projections) |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size and the RAM that the host tier leaves, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
