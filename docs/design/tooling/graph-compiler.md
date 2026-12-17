# Graph Compiler

With fully sharded data parallelism (FSDP), each rank holds a shard of a layer's weights.
While one transformer layer computes, the next layer can start gathering its weights if
its inputs are ready and the memory budget allows. The earlier the gather starts, the more
time it has to finish before the next layer needs the weights.

HyperParallel's `GraphCompiler` traces the forward pass, loss and backward pass together
in PyTorch FX. The tracer records collectives in the
model path. Compiler passes insert FSDP communication and can move eligible launches and
waits around independent computation. The Trainer manages data, token normalization,
gradient clipping, optimizer updates and checkpoints. [Compiler README] · [Pass order]

> **Design snapshot · December 1, 2026**
>
> This page follows [revision `2bb61d75`][Source revision] and the 21 diagrams in
> [RFC #1785][Source RFC #1785]. The APIs and limitations below apply to that revision.
> For later changes, see [How the interfaces evolved](#how-the-interfaces-evolved).

## Entry points and configuration

For a supported `TextTrainer` recipe, enable joint capture with both switches.

```yaml
compile:
  enabled: true
  use_joint_graph: true
```

Model assembly applies the tensor parallel (TP), expert parallel (EP) and context parallel
(CP) plans and retains `_source_shard_info`. The joint path skips eager FSDP and activation
checkpoint wrappers. `BaseTrainer` passes `model_inputs`, `labels` and `current_token_counts`
to the graph and reuses the `postforward` loss. The model builder handles decoder-layer
compilation separately. [CompileConfig] · [BaseTrainer entry point]

At this revision, the Trainer enables FSDP when the dense or expert shard degree exceeds
one. It also passes through recomputation, dynamic input, FSDP scheduling and DVM settings.
Setting `offload_budget_gb` or `offload_prefetch_n_layers` alone does not enable offload.
[Trainer configuration projection]

Standalone callers can use `PassConfig` to configure replica-only data parallelism (DP), pipeline
parallelism (PP), bucketing, attention offload and backend selection. The optional
`GraphParallelPlan` accepts fully qualified module names (FQNs) or globs for FSDP and
exact FQN lists for PP stages. The standalone `GraphTrainer` binds its optimizer after
sharding and clips gradients locally. [GraphCompiler API] · [GraphTrainer API]

## Joint capture and pass order

`trace_model_graph()` flattens the input pytree and records placeholder FQNs, state kinds, and order.
It temporarily rebinds parameters and buffers and runs `train_fn` with `torch.autograd.grad` inside
`make_fx`. The graph returns `[loss, grads..., loss_dict values...]` and replays against live state.
Capture records aliases and frozen parameters, retains FakeTensor examples, and skips inner compilation
wrappers. It uses zeros for unused slots to fix output arity. Matching eager `grad=None` behavior for
conditional execution, weight decay, and moment creation remains open. [Joint tracer]

Call `compile()` explicitly or let the first `forward_backward()` capture the graph.
Once the compiler starts passes that can mutate live parameters, it rejects another
compile on the same instance. If PyTorch lacks the autograd engine hook, the tracer can
identify backward nodes from dataflow. To copy a forward node's module stack to a
backward node, the tracer needs matching sequence numbers (`seq_nr`).
[GraphCompiler API] · [Backward metadata]

Pass order matters. Recomputation creates new backward uses of parameters. Running this
pass first lets FSDP place a second gather before those uses. Communication scheduling
runs before PP splits the graph into stages, while the scheduler can still see the
joint graph. [Pass order]

```mermaid
flowchart TD
    State["Flatten model state and batch"] --> Capture["Capture train_fn and autograd.grad in make_fx"]
    Capture --> Clean["Eliminate dead code and canonicalize FX"]
    Clean --> Activation["Optional activation recomputation or CPU offload"]
    Activation --> FSDP["Insert FSDP sharding and collectives when enabled"]
    FSDP --> Comm["Apply enabled bucketing and overlap passes"]
    Comm --> PP["Partition into pipeline stages when enabled"]
    PP --> Lower["Choose direct FX execution or compile eligible regions"]
    Lower --> Replay["Execute with live state and return loss and gradients"]
```

With `compile.dynamic=true`, user tensor dimensions can vary across batches.
`dynamic_arg_dims` takes precedence. It selects axes by dotted input path and dimension
index, including negative indices. An empty mapping selects no external dynamic axes.
Use a size greater than one for each selected axis during capture. Model state shapes
stay fixed. [Joint tracer] · [Dynamic input selection]

In dynamic mode, the compiler checks the input pytree, tensor metadata, static dimensions
and symbolic constraints. It also checks which inputs refer to the same tensor object.
This identity check does not detect shared storage between distinct views. A failed
check raises an error. [Input guards]

Even with fixed input shapes, expert routing can produce data-dependent receive lengths.
The tracer uses `ShapeEnv` and deferred runtime checks for these internal symbols.
This revision rejects dynamic inputs with PP. [Dynamic input design #1156]

For DeepSeek V4.1, the [text transform] can pad each document before packing. Set the
runtime adapter's `compress_ratios` to include every nonzero compression ratio the model
uses. Each document boundary must be divisible by the least common multiple (LCM) of
the configured nonzero ratios. With ratios 2 and 4, the LCM is 4. The adapter rejects
a boundary at token 6 before capture even if the packed row contains 8 tokens.
For aligned batches it passes compressed-key metadata into the graph as tensors. The runtime
must provide the required operators and gradients. Padding can still affect the Indexer KL
loss, router auxiliary loss and load statistics. [Packed input adapter] · [PAD tracking #1524]

## Parallel layouts and gradient reduction

### Parameter sharding and gradient ownership

`FSDP2Manager.parameter_mesh_bindings` supplies module ownership. The graph selects innermost
owners first and resolves aliases by parameter identity. `FsdpPlan` and `FsdpParamSpec` carry the
dense or expert group, degree, and strategy into `FSDPPass`. The pass pads dimension 0 to
equalize shards and trims gathers to valid shape. With `dp_mode=ddp`, weights stay whole and
gradients all-reduce. Scalars and supported unmarked parameters can use replicated reduction.
[Parameter mesh binding] · [FSDP plan] · [Parallel layout implementation #1421]

```mermaid
flowchart TD
    Local["Local parameter shard"] --> Gather["Forward all-gather, wait, and trim"]
    Gather --> Fwd["Forward consumers"]
    Fwd -->|Reshard| Free["Release full parameter storage"]
    Free --> Regather["Regather and restore views before backward use"]
    Fwd -->|Keep resident| Bwd["Backward consumers"]
    Regather --> Bwd
    Bwd --> RS["Pad gradients, reduce-scatter, and wait"]
    RS -->|FSDP| Grad["Local gradient"]
    RS -->|HSDP| AR["All-reduce on the replica group"]
    AR --> Grad
```

### Expert parallelism and expert data parallelism

EP routes tokens to the ranks that own the selected experts. Expert data parallelism (EDP)
determines how ranks share each expert's weights and synchronize gradients. The synchronous EP path
uses the shared router, expert ownership, grouped GEMM and weighted combine. Count exchange
determines each rank's receive lengths, which may be symbolic and can be zero. Functional
all-to-all exposes waits and dependencies to FX. [Variable-length EP collectives] · [EP design #1112]

```mermaid
flowchart TD
    Router["Route tokens and count rows by expert"] --> Counts["Exchange counts and infer splits"]
    Router --> Pack["Pack tokens in destination order"]
    Counts --> Dispatch["Functional payload all-to-all and wait"]
    Pack --> Dispatch
    Dispatch --> GEMM["Run grouped GEMM on received expert rows"]
    GEMM --> Return["Return expert outputs by all-to-all and wait"]
    Return --> Combine["Restore token order and combine with router weights"]
```

Within a stage, `MeshContext` derives EDP as `(DP × CP × TP) / EP` and divides it into
shard and replica groups using `edp_shard_size`. An expert shard degree of one keeps full
expert weights, and expert replicas still all-reduce gradients. Expert FSDP requires
`fsdp_enabled=True`, `fsdp_moe_mesh.edp_shard`, bound expert weights, and `PP=1`.
Arbitrary expert shard axes and graph EP overlap remain open. Dynamic splits can still require
host reads. [Expert mesh] · [Expert topology checks] · [Hybrid parallel evidence #1462]

### Tensor, sequence and context parallelism

The tracer records the functional collectives that TP wrappers execute on local tensors.
When the FSDP pass is enabled, `GraphCompiler` uses the source placements from model
assembly to identify replicated axes that require gradient synchronization. After the
data-parallel reductions, `FSDPPass` sums gradients across those axes. For a TP `Shard`,
each rank keeps its local gradient on that axis.
[Source layout reductions] · [Replicated gradient SUM] · [TP and SP design #1110]

CP runs in the model and attention adapters. The mesh includes CP in the dense FSDP
domain and the EDP calculation. The model and backend determine which CP operators
and streams are available. [CP design #1113]

Source-layout gradients scale by `1 / (DP × CP × loss_replicas)` before SUM reductions.
`loss_replicas` equals TP with `loss_parallel=false` and one with loss parallelism enabled.
The denominator follows the logical training layout and can differ from the size of a
particular communication group. For example, at `TP=CP=1` the expert gradient is
`SUM_EDP(g) / DP`, even for a singleton EDP group. End-to-end loss parallelism with EP or
mixed precision remains unverified. The graph rejects external parameter owners. Explicit
parameter replication, delayed synchronization, and parameter or gradient CPU offload
remain integration gaps.
[Source layout reductions] · [Hybrid parallel evidence #1462]

## Pipeline partitioning and scheduling

Standalone `PpPass` partitions the optimized FX graph by `nn_module_stack`, module FQNs,
and dataflow. It supports automatic layer splits and explicit stage lists, generates stage
forward and backward subgraphs, removes nonlocal live parameters, and installs a `call_module`
schedule entry. Capture uses microbatch shapes, and the final stage produces the loss.
[Graph pipeline design #1336] · [PpPass]

```mermaid
flowchart TD
    FX["Optimized joint graph"] --> Split["Assign nodes to stage owners"]
    Split --> StageFX["Build stage-local forward and backward FX"]
    StageFX --> Schedule["Install the microbatch schedule entry"]
    Schedule --> Forward["Execute a stage forward"]
    Forward -->|Send activations| Next["Run the downstream stage"]
    Next -->|Return gradients| Backward["Execute the stage backward"]
```

GPipe runs all microbatch forwards before backward. 1F1B alternates in steady state.
VPP maps `pp_degree × pp_chunks` stages to physical ranks, so rank `r` owns stages `r`,
`r + pp_degree`, and so on. PP+FSDP and PP+DDP use an internal `(pp, DP)` mesh with
stage-local DP and point-to-point traffic between matching replica coordinates. The schedule
runs P2P eagerly. TextTrainer integration, external-mesh PP+FSDP, PP+HSDP/TP/EP/CP,
mixed-precision PP, and valid-token normalization across stages remain open.
[Two-device VPP example] · [Companion eager pipeline design](../parallel/pipeline-parallel-training.md)

## Precision and activation memory

**Mixed precision.** `FSDP2Manager.mixed_precision_bindings` and `resolve_param_dtypes` share
the eager policy by parameter identity. An omitted per-parameter override inherits the
default. Explicit `None` uses the storage dtype for parameters or the incoming gradient
dtype for reduction. Graph capture inserts parameter, module I/O, and gradient casts while
persistent weights retain their storage dtype. With FP32 storage, BF16 compute and FP32
reduction, forward and backward gathers carry BF16 shards, and gradients cast to FP32
before reduction or single-device writeback.
[Mixed-precision design #1560] · [Graph mixed precision]

Actual parameter or gradient casts require DP and EDP replica degrees of one and `CP=1`.
They are incompatible with PP, deferred gradient sync, and explicit `replicate_params`.
Module I/O casts alone keep the existing schedule. [Mixed-precision implementation #1777]

**Recomputation.** Full mode covers selected repeated blocks, while selective mode targets
layer regions or explicit modules. The pass tags FX nodes by module scope, clones eligible
values before their first backward consumer, and marks clones with `autograd_backward`.
It saves values affected by RNG, unsafe mutation or aliasing, `SymInt` dependencies, or
liveness across units. By default, `ac_save_forward_all_gather=True` keeps relevant original
all-gather results. FSDP gathers inserted later follow the sharding policy. Hybrid mode is
rejected. Swap regions, full exclusions, and eager cache options lack equivalent graph actions.
[Recomputation design #1114] · [Recomputation configuration #1723] · [Hybrid tracking #1770]

**Activation offload.** Standalone `PassConfig(activation_swap="attention")` selects saved
`self_attn` activations. `CpuOffloadPass` groups storage aliases and selects eligible values
in descending byte order under a per-rank budget of 64 GiB by default (`0` is unlimited).
It skips tensors under 1 MiB, noncontiguous tensors, communication values, DTensors, unsafe mutations,
and shapes without a trace-time size hint. Reload uses runtime shape.

FX schedules `ao::` copies and waits according to liveness. The pass requires Torch's private
offload ops, pinned host memory, and target device support. It rejects PP and recomputation
in the same graph. The budget counts selected bytes. Peak pinned host bytes are measured separately.
`hyper_offload` remains eager-only. [CpuOffloadPass] · [Activation offload scope #1115]

## Communication scheduling and backend lowering

### Bucketing compatible collectives

`PassConfig.fsdp_bucketing` enables module-scoped all-gather (AG) and reduce-scatter (RS)
bucketing for effective multi-rank `dp_mode=fsdp`. `fsdp_bucket_modules` limits module scope.
Each `BucketPlan` matches group, phase, dtype, device, and reduction semantics and checks readiness,
first use, and barriers. Ranks compare plan digests. The pass rebuilds the plan after each rewrite.
AG unpacks into independent storages for separate release. RS packs destination-rank slices
and can return views where permitted. [Bucket planning and rank validation]

### Where communication can overlap computation

**Parameter gathers.** With `fsdp_allgather_prefetch` enabled, the default lookahead is
one consumer group in each phase. The scheduler also considers [attention intervals],
which can move a gather earlier. The shard must be ready, and the move must respect
data dependencies, side effects and storage lifetimes.

The default `max_in_flight_gb=0.25` allows 256 MiB per phase for prefetched weights
awaiting first use. Setting the budget to zero prevents early launches. The scheduler
can still move waits and views closer to their consumers.
[Parameter prefetch] · [Prefetch tracking #1248]

**Gradient reductions.** With `fsdp_overlap_grad_reduce` enabled, the scheduler can launch
a reduce-scatter once its inputs, layout and ordering constraints allow. Earlier layers can continue
their backward computation while the reduction is in flight. A consumer that needs the
reduced gradient must wait for completion. [Gradient scheduling] · [Overlap tracking #1116]

```mermaid
flowchart TB
    subgraph Forward["Forward pass"]
        direction LR
        A["Next layer's shard ready"] --> B["Launch all-gather"]
        B --> C["Wait and restore views"]
        D["Compute current layer"] --> E["Use next layer's weights"]
        C --> E
    end
    subgraph Backward["Backward pass"]
        direction LR
        F["Gradient and layout ready"] --> G["Launch reduce-scatter"]
        G --> H["Wait for reduced shard"]
        I["Independent backward work"] --> J["Use reduced gradient"]
        H --> J
    end
```

The arrows show dependencies. Any transfer time left when a consumer needs its input
remains exposed. Scheduling can change the order of FSDP collectives, so participating
ranks must use the same graph and scheduling settings.

Both FSDP switches default to true in [CompileConfig]. Recipes can override
them independently. The legacy `enable_overlap` flag selects the placeholder `AutoOverlapPass`.
The FSDP scheduler does not provide general TP, CP, EP or pipeline communication scheduling.
[FSDP overlap schedule]

### Execution backends

Standalone `inductor_mode` selects `off` for FX execution, `regional` for contiguous
compute regions bounded by collectives, waits and side effects, or `full` to include
more eligible nodes and enable peak-memory reordering by default. Side effects such as
storage release and offload retain eager boundaries. PP lowers each stage's forward
and backward FX with the schedule and P2P outside compiled regions.

On NPU, `compile.dvm: true` with both joint switches selects `regional + dvm`.
Explicit DVM requires Torch 2.10 or later with `regional_inductor`, a matching loaded
`torch_npu` backend, and `TORCHINDUCTOR_NPU_BACKEND=dvm` set before import. Validation
runs before model mutation. Unsupported DVM operator groups fall back to the regular
NPU backend, where MLIR fallback may require `torch_mlir`. With the default backend and
missing regional support, FX continues with `inductor_compiled=unavailable`.
[Backend validation] · [DVM device test]

## Optimizer state and checkpointing

Graph gradients accumulate on live parameters by FQN. The ordinary `grad` path casts each
microbatch gradient to parameter storage dtype before accumulation. The FP32-main
`main_grad` path accumulates in reduction dtype. BaseTrainer then normalizes by valid
tokens over DP × CP, performs shared global `clip_grad_norm_`, and runs the optimizer
and LR scheduler. Reconstructed `parameter_layouts` describe source TP/EP placements,
physical FSDP shards, padding, and `StridedShard` order so clipping counts replicated
values once. [Gradient accumulation] · [Optimizer layouts]

AdamW and Muon use the existing optimizer implementations. Deferred Muon binding uses
`optimizer_parameter_layouts` and logical views with valid row counts. Separate FP32
master weights update the model shard and clear padding on copy-back. Parameter identity,
storage, and layout must stay stable after binding. Deferred binding rejects optimizer
swap, and Trainer restricts Muon and FP32-main resume to weights-only loading.
[Optimizer layouts] · [Muon integration #1630]

DCP reads model weights and mappable ordinary optimizer state against pre-compile
`source_parameter_layouts`. After the first compile, `post_compile_hook` re-shards
parameter-shaped state using the padded dimension-0 geometry and preserves scalar step
slots. Save and HF export use final layouts, valid rows, and logical chunk offsets.
Tied parameters are mapped by identity. State mapping is most complete for one contiguous
dimension-0 shard. Strided, off-axis, multi-axis, and factored state and cross-topology
resume have narrower or pending coverage.
[Checkpoint design #1732] · [Checkpoint implementation #1731] · [Optimizer state resharding]

```mermaid
flowchart LR
    Load["Load with source TP and EP layouts"] --> Compile["First compile materializes physical shards"]
    Compile --> Map["Remap matching optimizer state and keep scalar steps"]
    Map --> Train["Resume updates with final layouts"]
    Train --> Save["Save logical chunks using valid rows"]
```

## Validation scope

The following results come from the cited experiments. Each comparison applies to its own
model, input, precision policy and source revision.

| Workload | Configuration | Evidence |
| --- | --- | --- |
| Qwen3-0.6B | Four Ascend NPUs, two-way FSDP, TP2 with sequence parallelism, full recomputation, loss parallelism disabled | The authors report ten fixed-shape BF16 steps and six FP32 steps with dynamic online packing. [Qwen3 recipes] · [Fixed and dynamic examples PR #1735] |
| Qwen3-MoE | Eight Ascend NPUs, combinations of FSDP, EP and TP | The comparisons check gradient reductions, clipping, updated parameters and optimizer state. [Hybrid parallel evidence #1462] |
| Reduced DeepSeek V4.1 | Eight Ascend NPUs, four layers, 16 routed experts, fixed 128-token inputs, two microbatches per update, AdamW | The authors report identical loss, gradients, parameters and optimizer state across eager and joint FX runs over ten updates. [FSDP+TP+EP mixed-precision evidence #1776] |

The [DeepSeek V4.1 training example][Reduced expert-training recipe] uses a different
configuration. Its [Muon demo] uses randomly initialized weights, four layers, 16 routed
experts and 2,304-token rows. It combines BF16, FSDP4, TP2 with sequence parallelism,
EP2, EDP4 and full recomputation. CP and PP degrees are one. Loss parallelism and both
FSDP overlap options are disabled. This example provides no measurement of overlap gains.

**Performance.** To measure overlap, compare the same workload with each scheduling option
enabled and disabled. Report exposed communication time, peak device memory and step time
after warm-up. The [prefetch tests][Prefetch validation PR #1197] check scheduling and
correctness. A device trace shows how much communication actually overlaps computation.

**Backend execution.** The [DVM device test] compares numerical results on the NPU, checks
`inductor_compiled` and `inductor_backend`, and looks for generated `@dvm.kernel` code in the
Inductor cache. Identifying the kernels that ran and their durations requires a device trace.

**Coverage.** The [source RFC][Source RFC #1785] records a full device-matrix rerun as pending.
Training comparisons should check loss, gradients, parameters and optimizer state by step
and rank. Resume checks should also compare the next update and data cursor.
[Mixed-precision design #1560] · [Compiler unit tests] · [Ascend compiler system tests]

## How the interfaces evolved

The [December 16, 2026 revision][Later revision] includes these changes to the original design.

| Area | Changes in the later revision |
| --- | --- |
| Compiler entry points | Standalone callers use [`GraphCompiler` and `PassConfig`][Later API]. The [API cleanup] removed `GraphTrainer` and `GraphParallelPlan`. |
| Parallelism | The [Trainer pipeline] schedules microbatches for supported fixed-shape PP configurations. [Replica-only DP] can select DDP from the supplied mesh. Graph EP still requires `PP=1`. [EP checks] |
| Precision and memory | The [mixed-precision policy][Later precision] permits replica groups under the supported FSDP policy. Parameter and gradient casts still require `CP=1` and no PP. [Activation checkpointing][Later checkpointing] supports hybrid recomputation and region-based activation swap. |
| Backend and recovery | [ACLGraph] can replay eligible NPU regions with PP and Inductor disabled. For supported layouts, [deferred restore] binds the optimizer to the final parameter layouts before loading its state. |

[text transform]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/models/deepseek_v41/adapter/data/text_transform.py#L78-L121
[attention intervals]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/overlap/overlap_param_gather.py#L152-L194
[Parameter prefetch]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/overlap/overlap_param_gather.py#L288-L324
[Gradient scheduling]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/overlap/overlap_grad_comm.py#L206-L220
[Qwen3 recipes]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/examples/qwen3_graph/README.md#L3-L12
[Muon demo]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml#L14-L100
[Later revision]: https://github.com/mindspore-ai/hyper-parallel/commit/1cf468691e80dee6249afee2f3851b59c071d8ac
[Later API]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/__init__.py#L25-L48
[API cleanup]: https://github.com/mindspore-ai/hyper-parallel/commit/149a545ca6863bbc502d9362943e4bdc27120264
[Trainer pipeline]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/trainer/base.py#L1318-L1333
[Replica-only DP]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/compiler.py#L1298-L1326
[EP checks]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/compiler.py#L1416-L1430
[Later precision]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/compiler.py#L401-L416
[Later checkpointing]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/pass_config.py#L1366-L1388
[ACLGraph]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/pass_config.py#L715-L736
[deferred restore]: https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/trainer/callbacks/checkpoint_callback.py#L753-L788
[Source RFC #1785]: https://github.com/mindspore-ai/hyper-parallel/issues/1785
[Source revision]: https://github.com/mindspore-ai/hyper-parallel/commit/2bb61d755a47be7b08a994e7e0568760f6507743
[Compiler README]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/README.md
[CompileConfig]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/models/build_options.py#L120
[BaseTrainer entry point]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/trainer/base.py#L751
[GraphCompiler API]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L72
[GraphTrainer API]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/trainer.py#L45
[Trainer configuration projection]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/pass_config.py#L738
[Joint tracer]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/tracer/graph_tracer.py#L527
[Backward metadata]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/tracer/graph_tracer.py#L277-L363
[Pass order]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/pipeline.py#L97
[Dynamic input selection]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/tracer/dynamic_shapes.py#L68-L114
[Input guards]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/tracer/dynamic_shapes.py#L117-L163
[Dynamic input design #1156]: https://github.com/mindspore-ai/hyper-parallel/issues/1156
[Packed input adapter]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/models/deepseek_v41/adapter/data/runtime.py#L52-L102
[PAD tracking #1524]: https://github.com/mindspore-ai/hyper-parallel/issues/1524
[Parameter mesh binding]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L643
[FSDP plan]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/parallel/fsdp_pass.py#L85
[Parallel layout implementation #1421]: https://github.com/mindspore-ai/hyper-parallel/pull/1421
[Variable-length EP collectives]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/distributed/expert_parallel/collectives.py#L90
[EP design #1112]: https://github.com/mindspore-ai/hyper-parallel/issues/1112
[Expert mesh]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/distributed/mesh.py#L363
[Expert topology checks]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L750
[Hybrid parallel evidence #1462]: https://github.com/mindspore-ai/hyper-parallel/issues/1462
[Source layout reductions]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L1087-L1142
[Replicated gradient SUM]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/parallel/fsdp_pass.py#L1263-L1295
[TP and SP design #1110]: https://github.com/mindspore-ai/hyper-parallel/issues/1110
[CP design #1113]: https://github.com/mindspore-ai/hyper-parallel/issues/1113
[Graph pipeline design #1336]: https://github.com/mindspore-ai/hyper-parallel/issues/1336
[PpPass]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/parallel/pp_pass.py#L315
[Two-device VPP example]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/examples/pipeline_parallel/README.md
[Mixed-precision design #1560]: https://github.com/mindspore-ai/hyper-parallel/issues/1560
[Graph mixed precision]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/mixed_precision.py#L45
[Mixed-precision implementation #1777]: https://github.com/mindspore-ai/hyper-parallel/pull/1777
[Recomputation design #1114]: https://github.com/mindspore-ai/hyper-parallel/issues/1114
[Recomputation configuration #1723]: https://github.com/mindspore-ai/hyper-parallel/issues/1723
[Hybrid tracking #1770]: https://github.com/mindspore-ai/hyper-parallel/issues/1770
[CpuOffloadPass]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/cpu_offload.py#L843
[Activation offload scope #1115]: https://github.com/mindspore-ai/hyper-parallel/issues/1115
[Bucket planning and rank validation]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/bucketing/bucketing_pass.py#L255
[FSDP overlap schedule]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/overlap/schedule.py#L100
[Prefetch tracking #1248]: https://github.com/mindspore-ai/hyper-parallel/issues/1248
[Overlap tracking #1116]: https://github.com/mindspore-ai/hyper-parallel/issues/1116
[Backend validation]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/passes/inductor_pass.py#L229
[DVM device test]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/tests/torch/compile/_test_dvm_graph.py
[Gradient accumulation]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L1160
[Optimizer layouts]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/compiler.py#L204
[Muon integration #1630]: https://github.com/mindspore-ai/hyper-parallel/issues/1630
[Checkpoint design #1732]: https://github.com/mindspore-ai/hyper-parallel/issues/1732
[Checkpoint implementation #1731]: https://github.com/mindspore-ai/hyper-parallel/pull/1731
[Optimizer state resharding]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/optimizer_state.py#L102
[Fixed and dynamic examples PR #1735]: https://github.com/mindspore-ai/hyper-parallel/pull/1735
[FSDP+TP+EP mixed-precision evidence #1776]: https://github.com/mindspore-ai/hyper-parallel/issues/1776
[Reduced expert-training recipe]: https://github.com/mindspore-ai/hyper-parallel/blob/2bb61d755a47be7b08a994e7e0568760f6507743/hyper_parallel/compile/examples/dsv41_graph/README.md
[Prefetch validation PR #1197]: https://github.com/mindspore-ai/hyper-parallel/pull/1197
[Compiler unit tests]: https://github.com/mindspore-ai/hyper-parallel/tree/2bb61d755a47be7b08a994e7e0568760f6507743/tests/ut/compile
[Ascend compiler system tests]: https://github.com/mindspore-ai/hyper-parallel/tree/2bb61d755a47be7b08a994e7e0568760f6507743/tests/torch/compile
