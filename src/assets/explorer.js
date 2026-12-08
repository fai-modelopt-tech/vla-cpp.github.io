/* Model x backend explorer. Every latency and memory figure is copied from the per-device reports
   of the runtime's latest benchmark round (vla-bench, September-December 2026), every task-success
   rate from its LIBERO report, and every fixed-input check from its backend notes. These postdate
   the paper and use a different protocol, so they do not match its tables cell for cell.
   Nothing is interpolated: a pair without a number carries the report's reason instead. */
(function () {
  'use strict';

  /* Configuration from the reports' model table. ok is LIBERO-Object successes out of 200 and
     replay the actions executed per query, both from the LIBERO report (RTX 3090, defaults); null
     for MolmoAct2 and Cosmos3 Policy, which the LIBERO report has not run yet. ACT is in the reports
     but not here: it has no language input, so it is not a VLA. */
  var MODELS = [
    { id:'octo', name:'Octo-Small', head:'DDPM diffusion', steps:20, views:2, input:'256 + 128',
      chunk:4, replay:4, ok:16,
      note:'A diffusion head run for 20 steps over a 256 px primary view and a 128 px wrist view, ' +
           'with F32 weights as shipped. The fastest model on every device that runs it. OpenVINO ' +
           'cannot translate one of its ops yet, so it has no OpenVINO rows. Its 8% on ' +
           'LIBERO-Object is well below published results for this checkpoint and has not been ' +
           'investigated.' },

    { id:'turbo', name:'TurboVLA', head:'single-pass decoder', steps:1, views:2, input:'256',
      chunk:12, replay:12, ok:200,
      note:'A single-pass decoder over two 256 px views, with F32 weights as shipped. Lower-precision ' +
           'weights help it a lot: F16 weights cut its mean by 30–32% on the RTX 3090, 3060 and 5070 ' +
           'Laptop, and BF16 weights by 21–41% on the three Jetsons; SYCL and the IQ-10 build make ' +
           'them the defaults. It clears all 200 LIBERO-Object episodes.' },

    { id:'jepa', name:'VLA-JEPA', head:'flow matching (DiT)', steps:4, views:1, input:'256',
      chunk:7, replay:7, ok:200,
      note:'A Qwen3-VL tower and Qwen3 LM ahead of a DiT flow-matching head; its prompt carries 32 ' +
           'extra <code>&lt;embodied&gt;</code> tokens. It clears all 200 LIBERO-Object episodes.' },

    { id:'adapter', name:'VLA-Adapter', head:'bridge-attention policy', steps:1, views:1, input:'224',
      chunk:8, replay:8, ok:191,
      note:'DINOv2 and SigLIP towers and a Qwen2.5 LM, with a bridge-attention policy that predicts ' +
           'the 8-action chunk in one pass rather than refining it over solver steps.' },

    { id:'n15', name:'GR00T N1.5', head:'flow matching (DiT)', steps:4, views:1, input:'224',
      chunk:16, replay:16, ok:194,
      note:'A SigLIP tower, a Qwen3 LM and a VL self-attention block ahead of a DiT flow-matching ' +
           'head. Its action chunk is 16 steps of a 32-wide padded action.' },

    { id:'n16', name:'GR00T N1.6', head:'flow matching (DiT)', steps:4, views:1, input:'224',
      chunk:50, replay:16, ok:173,
      note:'The same SigLIP, Qwen3 and DiT layout as N1.5, with a 50-step chunk 128 wide. At ' +
           '173 of 200 it is the lowest of the three GR00T checkpoints on LIBERO-Object. It is also ' +
           'the ALOHA policy in the robot section below.' },

    { id:'n17', name:'GR00T N1.7', head:'flow matching (DiT)', steps:4, views:1, input:'256',
      chunk:40, replay:16, ok:196, suites:[95.5, 98.0, 97.5, 90.0, 95.3],
      note:'A Qwen3-VL tower and Qwen3 LM ahead of a DiT head, over a 40-step chunk 132 wide. ' +
           'Besides LIBERO-Object it is measured on all four LIBERO suites.' },

    { id:'bitvla', name:'BitVLA', head:'parallel decoding', steps:1, views:1, input:'224',
      chunk:8, replay:8, ok:200, suites:[95.5, 100.0, 91.5, 89.5, 94.1],
      note:'Ternary weights. The only published GGUF packs them as int2, and only CUDA builds load ' +
           'it, so BitVLA runs on the four NVIDIA cards and the three Jetsons and nowhere else. On ' +
           'CUDA it has its own pipeline: ternary GEMMs on tensor cores, whose int32 sums are exact ' +
           'in any order.' },

    { id:'smolvla', name:'SmolVLA', head:'flow matching', steps:10, views:2, input:'512',
      chunk:50, replay:10, ok:179,
      note:'A SigLIP tower over two 512 px views and a flow-matching expert. In LIBERO it replays 10 ' +
           'of each 50-action chunk, the best setting in its paper’s ablation, where upstream ' +
           'replans every step. <code>--mm-prec default</code>, with or without ' +
           '<code>--flash-attn</code>, is its fastest flag set on seven of the GPUs, by 15–40%, but ' +
           'it moves the action chunk.' },

    { id:'pi0', name:'π0', head:'flow matching', steps:10, views:2, input:'224',
      chunk:50, replay:50, ok:144,
      note:'A SigLIP tower and a Gemma prefix with an action expert. It replays the whole 50-action ' +
           'chunk in LIBERO, as its LeRobot config does, where openpi’s eval replans every 5. At ' +
           '144 of 200 it is well below published results for this checkpoint, which has not been ' +
           'investigated yet.' },

    { id:'pi05', name:'π0.5', head:'flow matching', steps:10, views:2, input:'224',
      chunk:50, replay:10, ok:195,
      note:'The π0 layout, with a prompt whose length follows the robot state.' },

    { id:'oft', name:'OpenVLA-OFT', head:'L1 regression head', steps:1, views:1, input:'224',
      chunk:8, replay:8, ok:197,
      note:'DINOv2 and SigLIP towers and a Llama-2 LM: the heaviest model, at about 15 GB of BF16 ' +
           'weights. It runs out of memory on the 12 GB RTX 3060, the 8 GB RTX 5070 Laptop, the ' +
           '6 GB Arc A380 and the 14 GiB VENTUNO Q, and was not attempted on the 4 GB Quadro T2000, ' +
           'the 8 and 16 GB Jetsons or hosts with 16 GB of RAM or less. The 16 GB RX 9060 XT holds it.' },

    { id:'evo1', name:'Evo-1', head:'flow matching', steps:32, views:1, input:'448',
      chunk:50, replay:14, ok:197,
      note:'An InternViT tower and a Qwen2 LM ahead of a 32-step flow-matching head, on one 448 px ' +
           'view. The slowest model on six of the twenty-four rows: four GPUs and two Hexagon NPUs. ' +
           'Cosmos3 Policy is slower on every row that runs it.' },

    { id:'molmo', name:'MolmoAct2', head:'flow matching (action expert)', steps:10, views:2, input:'256',
      chunk:10, replay:null, ok:null,
      note:'A ViT tower and a language backbone ahead of an action expert that predicts a 10-step ' +
           'chunk of the 7 LIBERO dims, padded to 32, from about 10.1 GB of BF16 weights. Too big ' +
           'for the 8 GB RTX 5070 Laptop and Orin Nano and the 6 GB Arc A380; on the Hexagon NPUs ' +
           'its weights fail to map, and the AI Boost NPU did not finish compiling it in an hour. ' +
           'Measured in the December round only.' },

    { id:'cosmos', name:'Cosmos3 Policy', head:'video-action diffusion (UniPC)', steps:30, views:2,
      input:'256', chunk:16, replay:null, ok:null,
      note:'Packs the two 256 px views into one 320×192 canvas and denoises 4 latent video frames ' +
           'together with a 16-step action chunk (position delta, 6D rotation, gripper) over 30 ' +
           'UniPC steps: the slowest model on every row that runs it. On Arm hosts (Apple M4, ' +
           'Jetson AGX Orin, Snapdragon X) its actions differ from the x86 reference by 0.2–0.4 on ' +
           'every backend, a host-side difference still being tracked down, so those rows are a ' +
           'latency only. Measured in the December round only.' }
  ];

  var SUITES = ['Spatial', 'Object', 'Goal', 'Long', 'Average'];

  /* mem names the report's memory columns, in order; chk says what a fixed-input check compares. */
  var DEVICES = [
    { id:'rtx5090', group:'Discrete GPUs', name:'RTX 5090', short:'RTX 5090', be:'CUDA', tag:'cuda',
      sub:'CUDA · 32 GB GDDR7', date:'2026-09-28', mem:['VRAM', 'Host RSS'], minOnly:true,
      note:'Contributed numbers, not re-measured: the minimum over five rounds, with no mean, ' +
           'percentiles, vision time or memory, and no flag screen. Its cells show that minimum.' },

    { id:'rtx3090', group:'Discrete GPUs', name:'RTX 3090', short:'RTX 3090', be:'CUDA', tag:'cuda',
      sub:'CUDA · 24 GB GDDR6X', date:'2026-12-06', mem:['VRAM', 'Host RSS'],
      note:'One of two cards in an i7-14700F host, the other idle, at its 350 W board power limit. ' +
           'The LIBERO success rates come ' +
           'from this card. VRAM is the process’s device memory from nvidia-smi, sampled every ' +
           '0.5 s; host RSS is its peak resident set.' },

    { id:'rtx3060', group:'Discrete GPUs', name:'RTX 3060', short:'RTX 3060', be:'CUDA', tag:'cuda',
      sub:'CUDA · 12 GB GDDR6', date:'2026-12-05', mem:['VRAM', 'Host RSS'],
      note:'In an i5-12400F host, at its 170 W board power limit. VRAM is the process’s device memory from nvidia-smi, sampled ' +
           'every 0.5 s; host RSS is its peak resident set.' },

    { id:'rtx5070l', group:'Discrete GPUs', name:'RTX 5070 Laptop', short:'RTX 5070 Laptop', be:'CUDA',
      tag:'cuda', sub:'CUDA · 8 GB GDDR7', date:'2026-12-05', mem:['VRAM', 'Host RSS'],
      note:'In an i9-14900HX laptop on AC power, performance profile, at up to 115 W. VRAM is the process’s device ' +
           'memory from nvidia-smi, sampled every 0.5 s; host RSS is its peak resident set.' },

    { id:'rx9060xt', group:'Discrete GPUs', name:'Radeon RX 9060 XT', short:'RX 9060 XT', be:'ROCm',
      tag:'rocm', sub:'ROCm · 16 GB GDDR6', date:'2026-12-05', mem:['VRAM', 'Host RSS'],
      chk:'HIP against the CPU build, both at F32 weights, which leaves only summation order',
      note:'RDNA 4 at 182 W, the most the driver allows (160 W by default). HIP runs the plain ggml ' +
           'graph: the fused CUDA nodes, BF16 activations and BitVLA’s int2 kernels are CUDA-only. ' +
           'Every model was checked against the CPU build on fixed inputs in the October round. VRAM ' +
           'is from the amdgpu KFD counters.' },

    { id:'a380', group:'Discrete GPUs', name:'Arc A380', short:'Arc A380', be:'SYCL', tag:'sycl',
      sub:'SYCL · 6 GB GDDR6', date:'2026-12-06', mem:['VRAM', 'Host RSS'],
      note:'In a Ryzen 5 5500 host, through Level Zero, with the card’s power limit raised from 43 W ' +
           'to its rated 75 W. SmolVLA, VLA-Adapter, GR00T N1.5 and GR00T N1.6 are 46–69% faster than ' +
           'in September, mostly from the fused SYCL graphs that are now on by default. VRAM is the ' +
           'device-local memory from the i915 fdinfo counters.' },

    { id:'t2000', group:'Discrete GPUs', name:'Quadro T2000', short:'Quadro T2000', be:'CUDA', tag:'cuda',
      sub:'CUDA · 4 GB GDDR6 · sm_75', date:'2026-11-05', mem:['VRAM', 'Host RSS'],
      note:'Turing without tensor cores, in an i7-10850H laptop under WSL2 at its 60 W limit. The ' +
           'fused CUDA kernels need sm_80, so the runtime checks the device first and runs the plain ' +
           'graph; BitVLA takes its sm_75 kernels. The 4 GB holds seven of the thirteen models of its round.' },

    { id:'agx', group:'Jetson boards', name:'Jetson AGX Orin', short:'AGX Orin', be:'CUDA', tag:'cuda',
      sub:'CUDA · 64 GB unified', date:'2026-12-05', mem:['RSS'],
      note:'MAXN with jetson_clocks on, on the bit-exact CUDA path: the defaults return the same ' +
           'bits as the plain ggml graph. Flags that change the numerics leave that path, so most are ' +
           'slower here. Memory is unified and the CUDA buffers are mapped into the process, so peak ' +
           'RSS is its whole footprint.' },

    { id:'nx', group:'Jetson boards', name:'Jetson Orin NX 16 GB', short:'Orin NX', be:'CUDA',
      tag:'cuda', sub:'CUDA · 16 GB unified', date:'2026-10-01', mem:[],
      note:'MAXN_SUPER. Latency only: on this board the resident set did not reliably capture the ' +
           'CUDA buffers. GPU load stayed at 94–98% with no throttling, so these are compute-bound.' },

    { id:'nano', group:'Jetson boards', name:'Jetson Orin Nano Super', short:'Orin Nano', be:'CUDA',
      tag:'cuda', sub:'CUDA · 8 GB unified', date:'2026-12-05', mem:['RSS'],
      note:'MAXN_SUPER with jetson_clocks on. Memory is unified and the CUDA buffers are mapped into the process, so peak ' +
           'RSS is its whole footprint.' },

    { id:'m4', group:'Integrated GPUs', name:'Apple M4', short:'Apple M4', be:'Metal', tag:'metal',
      sub:'Metal · 24 GB unified', date:'2026-12-05', mem:['RSS'],
      note:'10-core GPU. Memory is unified, so peak RSS includes the Metal buffers.' },

    { id:'b390sycl', group:'Integrated GPUs', name:'Arc B390 iGPU', short:'Arc B390', be:'SYCL',
      tag:'sycl', sub:'SYCL · Core Ultra X7 358H', date:'2026-12-05', mem:['Device', 'RSS'],
      note:'Through the OpenCL adapter: the Level Zero adapter crashes with that machine’s loader. ' +
           '45 W long-term power limit, which held for 87% of this section. The SYCL defaults run fused graphs for ' +
           'SmolVLA, VLA-Adapter, GR00T N1.5 and GR00T N1.6, and flash attention for SmolVLA, Evo-1, ' +
           'π0.5 and TurboVLA; Evo-1 and π0.5 fuse only with BF16 activations, their fastest flags. ' +
           'Device is the GPU buffer memory from the xe fdinfo counters.' },

    { id:'b390ov', group:'Integrated GPUs', name:'Arc B390 iGPU', short:'Arc B390', be:'OpenVINO',
      tag:'ov', sub:'OpenVINO GPU · Core Ultra X7 358H', date:'2026-12-05', mem:['Device', 'RSS'],
      chk:'the GPU plugin against the ggml CPU build at F32 weights, on the continuous action dims of six fixed inputs',
      note:'OpenVINO’s GPU plugin on the same chip. Each graph compiles on the first prediction, ' +
           'which the warmups absorb. Its defaults are 22% faster for SmolVLA and 21% for π0.5 than ' +
           'at llama.cpp b11223 under the same power limit. Device is the GPU buffer memory from the ' +
           'xe fdinfo counters.' },

    { id:'hexnpu', group:'NPUs', name:'Snapdragon X', short:'Snapdragon X', be:'Hexagon', tag:'npu',
      sub:'Hexagon NPU · CPU fallback', date:'2026-12-06', mem:['Working set', 'Private'],
      chk:'the NPU against a CPU F32 reference, at llama.cpp b11223, before this round',
      note:'A Snapdragon X X1-26-100 laptop on Windows 11, Balanced power plan with the Best ' +
           'performance overlay. Ops the NPU rejects run on the Oryon CPU. F16 is the default weight ' +
           'type. 1.5× to 10× faster than at llama.cpp b11223, mostly because v1.0.0’s Hexagon ' +
           'backend takes ops that used to fall back to the CPU. The weights live in shared memory, ' +
           'which counts toward the working set but not the private commit.' },

    { id:'iq10', group:'NPUs', name:'Dragonwing IQ-10', short:'Dragonwing IQ-10', be:'Hexagon', tag:'npu',
      sub:'Hexagon v81 NPU · CPU fallback · Linux', date:'2026-11-09', mem:['RSS', 'System RAM'],
      chk:'the NPU against the same build on the CPU at F32 weights without flash attention, on the views the LIBERO client sends',
      note:'A Qualcomm Dragonwing IQ-10 (IQX EVK, QCS8797) under Ubuntu 24.04, one of its four Hexagon ' +
           'sessions in use, with 16 Oryon threads for the ops the NPU rejects. F16 weights are the ' +
           'default; the NPU has no BF16 kernels. RSS leaves out the weights, which live in FastRPC ' +
           'buffers mapped for the NPU; system RAM is the drop in MemAvailable while the process ran, ' +
           'which counts them.' },

    { id:'ventunoq', group:'NPUs', name:'Arduino VENTUNO Q', short:'VENTUNO Q', be:'Hexagon', tag:'npu',
      sub:'Hexagon v75 NPU · CPU fallback · Linux', date:'2026-12-05', mem:['RSS', 'System RAM'],
      chk:'the NPU against a CPU-only build at F32 weights without flash attention, at llama.cpp b11223, before this round',
      note:'An Arduino VENTUNO Q (Qualcomm QCS8275) under Ubuntu 24.04, one Hexagon session in use, ' +
           'with 8 threads for the ops the NPU rejects. On this board the kernel refuses NPU mappings ' +
           'past a total of 1.3–3.2 GB, depending on the chunk size, and on its current kernel each process leaks part of that, so ' +
           'every run followed a restart of the NPU. Four models ran; the larger ones failed to map. ' +
           'Four threads pinned to the A78C cores keep the CPU fallback off the A55s and run ' +
           '13–30% faster for every model but SmolVLA; the fastest rows use them. RSS and system ' +
           'RAM are as on the IQ-10.' },

    { id:'ovnpu', group:'NPUs', name:'AI Boost NPU', short:'AI Boost', be:'OpenVINO', tag:'npu',
      sub:'OpenVINO NPU · Core Ultra X7 358H', date:'2026-12-05', mem:['Device', 'RSS'],
      chk:'the NPU against the ggml CPU build at F32 weights, on the continuous action dims of six fixed inputs (48 for π0)',
      note:'Runs every graph but Octo-Small’s and MolmoAct2’s, which did not finish compiling. It computes in F16 only, so a latency is not a correctness ' +
           'check here. Device is the NPU buffer memory from the intel_vpu fdinfo counters.' },

    { id:'i7', group:'CPUs', name:'Core i7-14700F', short:'i7-14700F', be:'CPU', tag:'cpu',
      sub:'CPU · 16 threads', date:'2026-09-30', mem:['RSS'],
      note:'65 W long-term power limit with no short-term cap, so the first calls of a process can ' +
           'run at boost power.' },

    { id:'i9', group:'CPUs', name:'Core i9-14900HX', short:'i9-14900HX', be:'CPU', tag:'cpu',
      sub:'CPU · 16 threads', date:'2026-09-30', mem:['RSS'],
      note:'Laptop on AC power, performance profile, 250 W power limits.' },

    { id:'x7cpu', group:'CPUs', name:'Core Ultra X7 358H', short:'Ultra X7 358H', be:'CPU', tag:'cpu',
      sub:'ggml CPU · 16 threads', date:'2026-12-05', mem:['RSS'],
      note:'ggml’s own CPU backend under a 45 W long-term power limit, which thermald lowers when ' +
           'the package runs hot: it held 45 W for only 14% of this section, at a median 94–95 °C. ' +
           'The first calls of a process can run at boost power, so read p50 for sustained latency.' },

    { id:'x7ovcpu', group:'CPUs', name:'Core Ultra X7 358H', short:'Ultra X7 358H', be:'OpenVINO',
      tag:'ov', sub:'OpenVINO CPU · 16 threads', date:'2026-12-05', mem:['RSS'],
      chk:'the CPU plugin against the ggml CPU build at F32 weights, on the continuous action dims of six fixed inputs',
      note:'OpenVINO’s CPU plugin on the same chip. At p50 it is 21–49% slower than ggml’s CPU ' +
           'backend on every model. It is where a translation is checked, since it computes in F32.' },

    { id:'i5', group:'CPUs', name:'Core i5-12400F', short:'i5-12400F', be:'CPU', tag:'cpu',
      sub:'CPU · 12 threads', date:'2026-09-30', mem:['RSS'],
      note:'Six cores and 15.4 GiB of RAM, with power limits effectively unlimited.' },

    { id:'r5', group:'CPUs', name:'Ryzen 5 5500', short:'Ryzen 5 5500', be:'CPU', tag:'cpu',
      sub:'CPU · 12 threads', date:'2026-09-30', mem:['RSS'],
      note:'Zen 3 at stock power, 15.5 GiB of RAM.' },

    { id:'oryon', group:'CPUs', name:'Snapdragon X', short:'Snapdragon X', be:'CPU', tag:'cpu',
      sub:'Oryon CPU · 8 threads · Windows', date:'2026-12-06', mem:['Working set', 'Private'],
      note:'The Hexagon build with the NPU switched off. It defaults to F16 weights; Oryon has no ' +
           'BF16 matmul, and BF16 weights run about 2× slower. With F16 weights these rows are 35–60% ' +
           'slower than at llama.cpp b11223, a change in the Arm CPU path not yet pinned to a commit. ' +
           'Clocks are uncontrolled, so these rows vary more than on the desktop hosts.' }
  ];

  /* ---------------- measurements ---------------- */

  /* Defaults, per device and model: [min, mean, p50, p90, vision] in ms, then the device's memory
     columns in MiB, from each report's latency table. null where the report gives no number.
     T is the fastest flag set where it beats the defaults: [flags, min, mean, p50, p90, vision,
     change in mean, %]. Both are generated from the reports; do not edit by hand. */
  var R = {
    rtx5090: { octo:[2.69,null,null,null,null,null,null], turbo:[4.88,null,null,null,null,null,null], jepa:[14.3,null,null,null,null,null,null], adapter:[16,null,null,null,null,null,null], n15:[16.1,null,null,null,null,null,null], n16:[19.4,null,null,null,null,null,null], n17:[19.5,null,null,null,null,null,null], bitvla:[20.8,null,null,null,null,null,null], pi0:[28.8,null,null,null,null,null,null], pi05:[29.2,null,null,null,null,null,null], oft:[34.5,null,null,null,null,null,null], smolvla:[38.2,null,null,null,null,null,null], evo1:[49.1,null,null,null,null,null,null] },
    rtx3090: { octo:[4.3,4.3,4.3,4.3,0.6,870,655], turbo:[7.8,8.1,8.2,8.2,null,1168,649], bitvla:[19.7,19.8,19.8,19.9,4,1462,1257], jepa:[23.4,23.6,23.6,23.8,6.6,4168,768], n17:[30.1,30.4,30.2,31,null,5210,771], adapter:[30.3,30.6,30.6,30.8,14.2,3072,1210], n16:[32.9,33.1,33.1,33.2,7.7,4866,779], n15:[33.6,34,33.8,34.7,7.9,3850,840], smolvla:[57.9,58.4,58.4,58.7,24.3,2256,874], pi05:[89.6,90.1,90,90.3,15.7,5880,845], pi0:[90.1,90.7,90.7,91.1,15.5,5798,837], evo1:[98.1,98.3,98.3,98.5,33.3,1776,830], oft:[128.6,129.1,128.9,129.6,15.1,14910,1182], molmo:[204.5,205.6,205.7,206.1,3.1,9192,800], cosmos:[1641.3,1665.3,1663.4,1683.2,5.9,6474,1892] },
    rtx3060: { octo:[7,7.1,7.1,7.2,0.9,700,577], turbo:[17.4,17.6,17.6,17.7,null,998,570], bitvla:[45,45.2,45.2,45.4,7.1,1310,1180], jepa:[46.5,46.8,46.8,46.9,15,3998,688], adapter:[61.1,61.2,61.2,61.2,32.1,2898,1132], n16:[68.6,68.7,68.7,68.8,17.6,4696,694], n17:[68.7,68.7,68.7,68.7,null,5050,692], n15:[73.4,73.5,73.5,73.6,17.6,3680,756], smolvla:[108.3,108.5,108.5,108.7,53.8,2084,791], evo1:[190.6,190.9,190.8,191,82.2,1624,747], pi05:[195.9,196.1,196.1,196.2,34.7,5728,762], pi0:[196,196.2,196.2,196.3,34.6,5646,754], molmo:[444.2,444.8,444.6,445.2,3.7,9022,717], cosmos:[4079.3,4105.3,4101.5,4114.8,14.5,6304,1813] },
    rtx5070l: { octo:[4.4,4.4,4.4,4.5,0.6,778,736], turbo:[12,12.1,12,12.1,null,1078,728], bitvla:[28.6,28.7,28.7,28.8,5,1328,1259], jepa:[32.3,32.4,32.4,32.6,9.6,4078,848], adapter:[46,46.5,46.1,47.6,24.4,2982,1214], n17:[51.5,51.6,51.6,51.7,null,5130,855], n16:[58.4,58.5,58.5,58.6,15,4766,862], n15:[62.4,62.6,62.6,62.8,15,3788,900], smolvla:[73.1,73.2,73.2,73.3,33.6,2112,947], evo1:[129.7,131.9,131,135.2,52.6,1700,901], pi05:[145.1,145.3,145.2,145.5,29.6,5762,901], pi0:[145.2,145.4,145.4,145.4,29.5,5720,897], cosmos:[2497.4,2498,2498.1,2498.4,10.4,6336,1894] },
    rx9060xt: { octo:[14.1,14.2,14.2,14.3,1.9,817,661], turbo:[33.9,34,34,34.2,null,1113,669], jepa:[65.8,66.6,66.7,67.2,22.8,4166,953], adapter:[70.2,71.1,71.3,71.8,35.4,3143,1216], n15:[79.2,79.9,79.7,80.3,21.3,3925,1216], n16:[95,96,95.8,96.9,20.7,4870,958], n17:[97.3,98.3,98.2,99.1,22.4,5224,962], oft:[179.8,180.9,180.9,181.5,36.2,14899,1201], smolvla:[205.8,206.7,206.6,207.5,52,2301,1217], pi0:[216.5,218.7,218.5,220.4,41.4,5789,1213], pi05:[218.5,221,220.7,223.4,40.8,5814,1234], evo1:[233.1,233.7,233.5,234.2,79.8,1868,1221], molmo:[557.8,560.7,560.8,562.4,3.7,9032,1027], cosmos:[5225.3,5248.2,5250.9,5257.1,27.3,6649,1747] },
    a380: { octo:[62.9,63.6,63.4,64,4.6,588,550], turbo:[94.1,94.3,94.3,94.5,null,568,599], adapter:[220.5,221.1,221.1,221.6,66.2,2741,977], n15:[222.2,222.7,222.7,223.1,37.2,3522,526], smolvla:[227.8,228.5,228.4,229.2,60.2,1097,561], n16:[244.1,244.6,244.5,245.1,37.6,4551,502], jepa:[356.4,357.2,357.3,357.8,109.3,3858,468], n17:[616,619,618.4,619.4,109.7,4916,493], pi05:[635.5,636.9,637,638.1,171.9,5668,510], pi0:[709.2,711.9,711.6,713.7,172.2,5411,550], evo1:[723.2,724.1,724,724.4,175.5,1422,563] },
    t2000: { octo:[23.2,24.6,24.1,26.4,2.8,627,400.4], turbo:[104.9,105.5,105.5,105.8,null,923,396.2], adapter:[513.2,514.3,514.4,515.1,295.8,2865,1019.6], smolvla:[531.9,535,534.4,537.4,291,2023,414.9], evo1:[1114.8,1117,1116.2,1119.9,507.3,1547,465.9], bitvla:[1286.3,1287.5,1287.1,1288.5,167.9,1255,1129.7], jepa:[2330.4,2345.8,2346.8,2355.1,106.2,3925,365.8] },
    agx: { octo:[11.5,11.5,11.5,11.5,1.6,1036], turbo:[25.8,25.8,25.8,25.9,null,1315], jepa:[55.8,55.8,55.8,55.9,17.2,4432], bitvla:[72.2,72.3,72.3,72.4,14.3,2232], adapter:[77.3,77.3,77.3,77.4,38.3,3764], n17:[91.9,92,92,92,null,5482], n15:[93.7,93.7,93.7,93.8,20.3,4172], n16:[99,99,99,99.1,20.4,5138], smolvla:[157.2,157.6,157.4,158.5,68.3,2623], pi05:[261.8,261.9,261.8,262,40.3,6125], pi0:[263.2,263.4,263.3,263.5,40.1,6001], evo1:[289.9,290,290,290.1,119.3,2089], oft:[294.9,295,295,295,39.8,15454], molmo:[692.8,693,693,693.1,6.7,9474], cosmos:[6113.8,6116.2,6116.2,6117,32.4,7798] },
    nx: { octo:[27.4,27.5,27.5,27.5,2.9], turbo:[79.7,79.8,79.8,79.8,null], jepa:[176.7,176.8,176.7,176.8,73.6], n17:[251.4,251.8,251.6,251.9,73.5], n16:[252.1,252.3,252.2,253.1,76.5], n15:[260.8,261.1,261,261.7,76.5], bitvla:[269.1,269.2,269.2,269.2,50.6], adapter:[270.7,270.8,270.8,270.9,151.8], smolvla:[411.2,411.5,411.4,411.8,261.7], pi0:[739.6,740,740,740.2,152.7], pi05:[742.9,743.2,743.1,743.4,152.2], evo1:[893.2,894,894.1,894.2,454] },
    nano: { octo:[25.3,25.3,25.3,25.4,3.1,1004], turbo:[66.1,67,66.7,67.7,null,1290], jepa:[113.2,114.2,114,115.1,36.6,4403], bitvla:[164.2,164.2,164.3,164.3,31.5,2200], adapter:[174.8,175.5,175.4,176.2,89.5,3735], n17:[176.9,177.2,177.1,177.5,null,5445], n16:[194.8,194.9,194.9,195.1,45.2,5110], n15:[210.2,210.9,210.7,211.7,45.1,4131], smolvla:[320,320.5,320.5,321,156.4,2558], pi0:[617.5,619.7,619.7,620.5,89.6,6101], pi05:[622.9,624,623.9,624.5,89.2,6088], evo1:[659.1,660,660,660.7,301,2061] },
    m4: { octo:[21.4,21.5,21.5,21.7,4.2,857], turbo:[64.6,65.6,65.7,65.9,null,1141], jepa:[242.1,244.1,244.2,244.5,86.7,4051], adapter:[309.6,314.9,315.1,315.4,174.6,3723], n17:[320.3,328.1,329,329.6,86.6,5088], n16:[330.7,334.5,334.5,336.1,100.8,4755], smolvla:[353.9,359.1,359.4,359.8,216.2,1218], n15:[364.8,366.5,366.7,367,99.7,3734], evo1:[813,820.8,822,822.9,383.4,1647], pi05:[1142,1159.1,1153,1179,199.7,5933], pi0:[1142.3,1154.2,1153.8,1165.2,200.1,5518], oft:[1653.2,1679,1659.6,1731.6,179.7,15435], molmo:[1879.6,1890.2,1891.1,1892.2,1.4,9026], cosmos:[9848.2,9869.2,9873.3,9879.7,115.8,7942] },
    b390sycl: { octo:[15.6,15.8,15.7,15.9,1.5,833,458], turbo:[24.8,24.9,24.9,25.2,null,681,461], smolvla:[60.3,60.4,60.4,60.6,15.7,1199,445], adapter:[61.7,61.9,61.9,62.1,22.3,2841,1077], n15:[99.5,99.7,99.6,99.8,12.7,3686,428], jepa:[100.2,100.3,100.3,100.4,38.5,4031,431], n16:[104.6,104.8,104.8,105,12.9,4718,420], n17:[174.9,175.3,175.2,175.7,38.6,5094,420], evo1:[264.8,265.3,265.1,266.2,74.5,1544,523], pi0:[265.9,266.2,266.1,266.5,56.5,5549,489], pi05:[271.1,271.4,271.4,271.7,55.9,5748,553], oft:[433.1,434.5,434.2,436.2,79.2,14616,1049], molmo:[877,878,877.7,879.4,2.7,8873,440], cosmos:[2657,2660,2660.3,2662.9,40.5,6531,1792] },
    b390ov: { turbo:[27.6,27.8,27.7,28.2,null,1078,1547], n15:[99.4,100,100,100.4,37,10507,6657], n16:[107.7,110.3,108,108.5,14.7,14720,9924], jepa:[109.2,110,109.9,110.4,18.8,9385,5009], n17:[113.4,113.8,113.9,114.1,18.8,15033,11000], adapter:[160.3,161.4,161.4,162.2,82.6,7437,3572], smolvla:[167.7,169.1,169,170.2,111.2,4209,3646], pi05:[179.9,180.1,180.1,180.3,33.5,15964,11458], evo1:[520.5,549.5,524.9,582.9,250.7,4978,3230], pi0:[570.7,586.5,581.5,600.5,82.5,25055,17017], oft:[1188.8,1207.4,1209.1,1215.7,85.7,42611,15264], molmo:[1213.2,1216.1,1216.1,1218.1,2.6,26092,10317], cosmos:[1495.4,2322.6,1964.5,3792.7,18,11563,7776] },
    hexnpu: { octo:[93.8,103.9,103.3,112.5,18.9,647,219], turbo:[196.6,221.3,224.4,239.5,null,904,209], n15:[523.6,539.9,536.3,547.6,140.5,3534,168], jepa:[516.8,575.8,568.8,617.1,289.5,3865,1119], smolvla:[656.8,657.9,657.8,659,306.9,1075,331], adapter:[687.8,724.7,718.1,757.6,319.8,2776,862], n16:[717.6,745,742.6,777.6,306.9,5575,369], n17:[698.7,753.3,753.3,785.6,295.2,4951,654], pi05:[1112,1118.4,1118.6,1121.2,281.9,5669,245], pi0:[1122.5,1138.3,1139.3,1145.1,284.2,5393,245], evo1:[1660.5,1683,1683.4,1700.3,725.3,1524,276], cosmos:[14017.6,14460,14429.7,14668,359.1,6671,1579] },
    iq10: { octo:[81.2,85.6,83.6,91.1,21.9,252,743], turbo:[184,191.9,191.4,197.1,null,249,1047], jepa:[490.2,498.4,497.9,505.6,199,184,4012], n15:[524.7,525.9,525.7,527.8,138.6,162,3644], smolvla:[583.5,584.4,584.2,585.2,229.9,145,1194], adapter:[662,668.3,666,677.9,257.9,872,3600], n16:[731.7,733.7,733.1,735.1,194.5,274,5691], n17:[739.2,742.7,741.9,746.2,197.7,191,5049], pi05:[1103.9,1106.8,1106.1,1109.9,277.2,285,5790], oft:[1121.4,1123,1121.9,1126,262.4,844,15323], pi0:[1127.8,1131.2,1130.8,1134.6,276.9,285,5531], evo1:[1650.2,1658.4,1656.5,1666.6,821.1,319,1553] },
    ventunoq: { octo:[150.1,168.7,168.3,177.1,61.6,198,769], turbo:[294.3,314.5,309.7,329.7,null,194,963], smolvla:[720.3,721.9,721.9,722.5,351.8,90,1092], evo1:[3672.8,3714.7,3699.4,3729,2239,263,1526] },
    ovnpu: { turbo:[23.4,24.9,23.8,28.9,null,486,1787], jepa:[91.5,92.2,92,92.9,23,3953,8772], adapter:[123.1,124.1,124,125,49.4,3129,6970], n15:[133.8,134.5,134.5,135.1,28.1,3752,9705], n17:[145.5,146,145.9,146.5,23,5083,12384], smolvla:[153.9,155.1,155.1,156.1,54.6,1191,5038], n16:[161.3,162.1,162.2,162.6,28.1,4923,12091], evo1:[253,253.8,253.8,254.6,76.7,1528,5582], oft:[408.6,409.3,409.5,409.9,51,14975,35241], pi05:[409.6,411.6,411.4,413.7,56.4,5785,14873], pi0:[413.3,415,414.5,415.6,57,5594,14242], cosmos:[3470.3,3472.5,3472.1,3474.9,16.5,6264,14782] },
    i7: { octo:[39.8,39.9,39.9,39.9,5.4,622], turbo:[195.1,257.5,285.7,294.8,null,854], jepa:[825.5,1192.8,1211.7,1213.2,394.6,3822], adapter:[1140.6,1585.4,1599.6,1602.2,918.7,2707], n17:[1453.4,1455.2,1455.5,1456.2,403.6,4882], n16:[1627.9,1631.5,1631.1,1633.8,500.6,4524], smolvla:[1689.2,1691.4,1691.5,1692.7,1083.6,1100], n15:[1913.8,1915.1,1915.1,1916.2,500.4,3499], evo1:[4159.6,4164.7,4164.5,4168.4,1941.3,1431], pi05:[6068.1,6078,6077.8,6083.2,993.9,5657], pi0:[6455.7,6465.7,6467.3,6471.3,1022.3,5355], oft:[9869,9881.1,9882,9892.2,963.3,14797] },
    i9: { octo:[67,71.8,72.2,75,8.4,622], turbo:[314.7,325.9,325.5,333.7,null,854], jepa:[1227.2,1273.3,1280.7,1294.7,400.9,3822], n17:[1505.5,1530.8,1533,1545.2,400.5,4883], adapter:[1659.3,1689.6,1684.4,1729.9,980.8,2706], n16:[1688.9,1721.9,1717.9,1745.8,496.1,4524], smolvla:[1822.6,1855.6,1854.4,1874.7,1179.1,1099], n15:[1935.4,1966.1,1968.8,1983,494,3499], evo1:[4118.2,4155.7,4152.5,4184.5,1875.2,1431], pi05:[5735,5913.9,5799.2,6092.9,1001.6,5657], pi0:[6182.1,6342.8,6250.5,6507.3,1035.7,5353], oft:[9126.4,9636.7,9836.8,9854.8,1008.6,14796] },
    x7cpu: { octo:[47.7,52.2,52.6,53.8,6,622], turbo:[165.8,168.1,167.7,171.7,null,855], jepa:[982.9,1040.4,1047.3,1061.1,345.8,3822], smolvla:[1299.9,1366.7,1365.6,1368,803.1,1101], n17:[1312.9,1335.2,1335.9,1347.8,359.2,4884], adapter:[1401,1415.1,1415.5,1423.5,826.7,2707], n16:[1452.9,1481.3,1476.3,1503.6,433.5,4525], n15:[1634.5,1677.9,1679.9,1691.7,432.5,3500], evo1:[3301.4,3390.8,3372.8,3480.4,1661.8,1432], pi0:[4912.2,5045.5,5023.6,5173.8,848.6,5354], pi05:[4941.7,5056.7,5072.3,5112.6,867,5657], molmo:[7637.5,7717.2,7704.8,7798.1,3.6,8700], oft:[7661.1,8079.7,8056.3,8328.8,831.1,14797], cosmos:[41351.4,41576.2,41563.7,41780.1,182,6290] },
    x7ovcpu: { turbo:[233.9,237.2,236.8,239.7,null,1813], jepa:[1301.7,1330.2,1327.5,1352.2,460.9,11689], smolvla:[1626.6,1662.1,1654.6,1704.1,1096,4183], adapter:[1701,1749.7,1749.5,1767.7,1046.9,7891], n17:[1891.6,1937,1935.7,1958.1,458.6,14924], n16:[2115.4,2197.8,2205.9,2220.5,531.9,13829], n15:[2271.8,2339.4,2346.5,2377.8,595.3,10634], evo1:[4185.6,4320.4,4320.1,4384.1,1904.8,4762], pi0:[7008.7,7157.3,7173.8,7225.9,1185.9,15826], pi05:[7043.5,7158.2,7154.5,7203,1187,16604], molmo:[10075.8,10474,10506.7,10749.8,3,28427], oft:[11157.3,11279.1,11265.1,11342.6,1105.6,43075], cosmos:[54396.9,55687.7,55980.6,56168,117.6,17697] },
    i5: { octo:[78.1,78.9,78.5,80.4,9.5,623], turbo:[392.7,394.9,393.9,396.6,null,855], jepa:[1668.5,1674.6,1674.4,1680.9,568.6,3823], n17:[1973.6,1982.7,1981.6,1991.9,567.5,4884], adapter:[2165.7,2179.3,2177.6,2186.4,1285.5,2707], n16:[2216.8,2228.1,2227,2234.8,699.7,4524], smolvla:[2288.4,2304.3,2296.6,2338.6,1520.8,1101], n15:[2681.4,2692.9,2691.6,2702.3,697.4,3500], evo1:[5435,5474.8,5456.3,5521.2,2682.3,1432], pi05:[8637.9,8653.7,8651.9,8671.8,1388.6,5657], pi0:[8953.5,8979.1,8975.9,8994.5,1413.9,5356] },
    r5: { octo:[96.6,97.2,97.1,97.5,11.2,622], turbo:[475.7,476.1,476.1,476.4,null,855], jepa:[2133,2147.9,2136.5,2144.8,726.6,3823], n17:[2518.8,2525.3,2522.6,2534.5,728,4884], adapter:[2781.7,2804.8,2798.3,2803.6,1623,2707], n16:[2826,2833.3,2827.5,2842.3,892.4,4524], smolvla:[3124.3,3131.8,3131.5,3138.8,2125,1101], n15:[3447,3461.6,3450.2,3471.3,887.2,3500], evo1:[7347.2,7385.4,7381.8,7400.9,3651.6,1432], pi05:[11225.6,11333.6,11342.5,11402.1,1788.3,5656], pi0:[11321.3,11439.9,11443.3,11505.5,1810.5,5355] },
    oryon: { octo:[128,134.4,131.4,140.5,14.4,623,730], turbo:[539,590.4,608,630.7,null,852,1020], jepa:[2397.7,2555.8,2467.4,2853.7,846.5,3818,4881], n17:[2871.1,3047.4,2908.4,3288.8,845.2,4878,5453], smolvla:[3032.2,3118.8,3079.6,3228,1888.9,1049,1337], adapter:[3104.5,3281.4,3195.8,3546.7,1858,2730,3510], n16:[3544.7,3776.1,3611.5,4036.7,1425.6,5330,5457], n15:[3823.5,4157.5,4288.6,4327,1064,3477,3588], evo1:[7360.7,8197.9,8264.3,8525.8,3610.5,1354,1494], pi0:[13077.2,15109.3,14966,15847.8,2283.5,5302,5454], pi05:[13561.8,15201.7,15205.9,16016.6,2293,5644,5676], molmo:[26483.1,27811.6,27721.1,28522.9,5.6,8685,8738], cosmos:[126406,130371.8,128890.1,132749.1,1074.8,6284,7684] }
  };

  var T = {
    rtx5090: {   },
    rtx3090: { turbo:['--weight-dtype f16',5.5,5.7,5.7,5.7,null,-30], jepa:['--weight-dtype f16 --flash-attn',19.8,20,19.9,20.2,5.7,-15], n17:['--weight-dtype f16',28.6,29,29,29.1,null,-5], n15:['--weight-dtype f16',28.8,29,29,29.2,6.8,-15], n16:['--weight-dtype f16',30.9,31.3,31.3,31.5,6.6,-5], smolvla:['--flash-attn --mm-prec default',48.5,48.7,48.7,48.9,18.1,-17], pi0:['--weight-dtype f16 --flash-attn',78.2,78.5,78.5,78.8,16.4,-13], evo1:['--weight-dtype f16 --flash-attn',81.1,81.4,81.4,81.6,22.3,-17], pi05:['--weight-dtype f16',82.6,83,83,83.2,13.5,-8], oft:['--weight-dtype f16 --flash-attn',90.3,91.4,90.8,92.7,16.6,-29], molmo:['--weight-dtype f16 --flash-attn',147.9,148.8,148.9,149.8,3.1,-28], cosmos:['--flash-attn --mm-prec default',820.7,831.8,832.6,837.9,6.1,-50] },
    rtx3060: { turbo:['--weight-dtype f16',11.9,11.9,11.9,12,null,-32], jepa:['--weight-dtype f16 --flash-attn',38.8,39,39,39.2,12.1,-17], n17:['--weight-dtype f16 --flash-attn',57.7,57.9,57.9,58,null,-16], n15:['--weight-dtype f16 --flash-attn',60.5,61,61,61.3,14.3,-17], n16:['--weight-dtype f16 --flash-attn',64.2,64.4,64.4,64.5,14,-6], smolvla:['--flash-attn --mm-prec default',91.4,91.6,91.6,91.7,44.3,-16], pi0:['--weight-dtype f16 --flash-attn',167.5,168.1,168.1,168.3,34,-14], evo1:['--weight-dtype f16 --flash-attn',169.3,169.5,169.5,169.6,59.7,-11], pi05:['--weight-dtype f16 --flash-attn',182.4,183.1,183.1,183.4,30.7,-7], molmo:['--weight-dtype f16 --flash-attn',303,304.3,304.5,305,3.7,-32], cosmos:['--flash-attn --mm-prec default',1932,1944.3,1945.1,1948.4,14.6,-53] },
    rtx5070l: { turbo:['--weight-dtype f16',8.4,8.5,8.4,8.6,null,-30], jepa:['--weight-dtype f16 --flash-attn',26.5,26.7,26.7,27.1,7.5,-18], n15:['--weight-dtype f16 --flash-attn',40.8,41.1,41,41.4,8.1,-34], adapter:['--weight-dtype f16',41.1,41.3,41.3,41.4,21.3,-11], n17:['--weight-dtype f16',45.2,45.3,45.3,45.3,null,-12], n16:['--weight-dtype f16',47.3,47.4,47.5,47.5,8.6,-19], smolvla:['--flash-attn --mm-prec default',60.5,60.6,60.6,60.7,27.3,-17], evo1:['--weight-dtype f16 --flash-attn',104.8,104.9,104.9,105,30.7,-20], pi0:['--weight-dtype f16 --flash-attn',110.1,113.7,113.9,115.9,20,-22], pi05:['--weight-dtype f16 --flash-attn',119,121,121.1,122.4,16.4,-17], cosmos:['--flash-attn --mm-prec default',1484.5,1484.8,1484.8,1485,10.5,-41] },
    rx9060xt: { turbo:['--weight-dtype f16 --flash-attn',31.6,32,32,32.5,null,-6], n15:['--flash-attn',74.9,76.1,76.2,76.7,19.8,-5], smolvla:['--flash-attn --mm-prec default',123.3,124.2,124.2,124.8,42.8,-40], pi0:['--flash-attn',209.5,211.6,211.4,213.7,38.4,-3], evo1:['--flash-attn --mm-prec default',215.9,216.4,216.2,217,63.8,-7], molmo:['--weight-dtype f16 --flash-attn',516.8,518.5,518.6,519.2,3.7,-8], cosmos:['--flash-attn --mm-prec default',1132.9,1139.2,1139.8,1142.8,27.4,-78] },
    a380: { n15:['--flash-attn',199.1,199.6,199.5,200.1,37.1,-10], n16:['--flash-attn',234,234.6,234.6,235.1,37.6,-4], jepa:['--weight-dtype bf16 --flash-attn',321.8,322.9,322.9,323.7,89.1,-10], n17:['--weight-dtype bf16 --flash-attn',580.2,584.5,583,587.5,89.3,-6] },
    t2000: { jepa:['--weight-dtype f16',1397.7,1402.3,1402.1,1405.7,406,-40.2] },
    agx: { turbo:['--weight-dtype bf16',20.5,20.5,20.5,20.5,null,-21], n15:['--flash-attn',89.7,89.8,89.8,90.1,19.3,-4], smolvla:['--mm-prec default',133.7,133.8,133.8,133.9,68,-15], evo1:['--flash-attn --mm-prec default',278.3,278.4,278.3,278.4,108.3,-4], molmo:['--flash-attn',528.4,528.9,529,529.2,6.7,-24], cosmos:['--flash-attn --mm-prec default',2423.8,2424.3,2424.2,2424.8,32.5,-60] },
    nx: { turbo:['--weight-dtype bf16 --flash-attn',46.7,46.8,46.8,46.8,null,-41], jepa:['--weight-dtype f16 --flash-attn',154.9,155,155,155.1,62,-12], n17:['--weight-dtype f16 --flash-attn',233,233.1,233,233.1,62,-7], adapter:['--weight-dtype f16',236.7,236.9,236.8,237.3,131.2,-13], n16:['--weight-dtype f16',243.1,243.3,243.2,244.1,68.3,-4], n15:['--weight-dtype f16 --flash-attn',249.2,249.5,249.4,250.1,70.9,-4], smolvla:['--flash-attn --mm-prec default',254.1,254.3,254.2,254.7,151.8,-38], pi0:['--weight-dtype f16 --flash-attn',597.6,597.9,597.8,598.2,140,-19], evo1:['--act-dtype bf16 --flash-attn',626,626.3,626.2,626.4,196,-30], pi05:['--weight-dtype f16 --flash-attn',664.7,665.1,665.1,665.6,135.8,-11] },
    nano: { turbo:['--weight-dtype bf16',46.6,46.7,46.6,46.7,null,-30], jepa:['--flash-attn',108.9,109.2,109.2,109.5,34.2,-4], n15:['--weight-dtype bf16 --flash-attn',199.9,200.2,200.1,200.3,42.1,-5], smolvla:['--mm-prec default',270,270.7,270.4,271.6,157.1,-16], evo1:['--flash-attn',631.1,632.1,631.9,633,273,-4] },
    m4: { turbo:['--weight-dtype f16 --flash-attn',54,54.8,54.9,55.1,null,-16], smolvla:['--flash-attn',323.9,328.9,329.4,330.4,187,-8], cosmos:['--weight-dtype f16 --flash-attn',9435.5,9465.6,9467.5,9481,114.3,-4] },
    b390sycl: { n15:['--flash-attn --mm-prec default',86.5,86.6,86.6,86.7,12.8,-13], jepa:['--flash-attn',91.4,91.5,91.4,91.8,31.6,-9], evo1:['--act-dtype bf16 --flash-attn',140.5,140.8,140.8,140.9,25.5,-47], pi05:['--act-dtype bf16 --flash-attn',163.3,163.6,163.6,163.9,15.1,-40], n17:['--flash-attn --mm-prec default',165.9,166.3,166.2,166.6,31.6,-5], pi0:['--act-dtype bf16 --flash-attn',239.6,240.3,240.4,240.9,45.6,-10], molmo:['--flash-attn',673.3,674,673.9,674.9,2.6,-23], cosmos:['--weight-dtype bf16 --flash-attn',1999,2000.6,2000.6,2001.5,40.6,-25] },
    b390ov: { turbo:['--flash-attn --mm-prec default',24.9,25.1,25.1,25.2,null,-10], n16:['--weight-dtype f16 --flash-attn',104.7,104.9,104.8,105,14,-5], smolvla:['--flash-attn',122.1,123.2,122.5,125.1,65.9,-27], evo1:['--flash-attn',432.9,442.6,435.5,474.4,142.1,-19], molmo:['--weight-dtype bf16 --flash-attn',1078.2,1081.5,1081,1082.9,2.6,-11], oft:['--flash-attn',1099.5,1107.4,1107.5,1114,85.9,-8], cosmos:['--weight-dtype f16',1498.7,1954.7,1780.6,2965.7,18.1,-16] },
    hexnpu: { jepa:['--weight-dtype bf16 --flash-attn',402.9,480.8,470.3,552.7,268.9,-16], n16:['--weight-dtype f16 --flash-attn',579.5,591,589.2,602.9,146.6,-21], n17:['--weight-dtype f16 --flash-attn',634.7,704.8,703.5,751.2,271.6,-6] },
    iq10: { jepa:['--flash-attn --mm-prec default',428.6,435,434.1,442.6,197.6,-12.7], n17:['--flash-attn --mm-prec default',714.1,719.2,718.5,725.5,196.6,-3.2] },
    ventunoq: { evo1:['--flash-attn 0',3109,3122.5,3120.7,3133.9,1957.6,-6] },
    ovnpu: {   },
    i7: { smolvla:['--weight-dtype bf16 --flash-attn',1546.8,1548.7,1547.7,1549.2,938.6,-8], evo1:['--flash-attn --mm-prec default',3893.4,3897,3896.2,3900.1,1673.1,-6] },
    i9: { smolvla:['--flash-attn',1630.3,1661.5,1658.8,1681.5,982.4,-10], evo1:['--flash-attn --mm-prec default',3906.7,3952.3,3951.2,3981.4,1711.6,-5] },
    x7cpu: { jepa:['--weight-dtype f16 --flash-attn',672.2,711.3,708.9,728.4,224.8,-32], n17:['--weight-dtype f16 --flash-attn',893.9,918.1,917.6,937.4,228.6,-31], smolvla:['--weight-dtype f16 --flash-attn',976.4,1000,1002.3,1013.8,559.8,-27], n16:['--weight-dtype f16 --flash-attn',1015.1,1036.9,1030.2,1074.7,285.2,-30], adapter:['--weight-dtype f16 --flash-attn',1038.6,1071.5,1073.8,1085.1,629.6,-24], n15:['--weight-dtype f16',1189.7,1233,1221.6,1276.3,317.8,-27], evo1:['--weight-dtype f16 --flash-attn',2526.7,2595,2589.6,2677.4,1206.1,-23], pi0:['--weight-dtype f16',3771.1,3983.5,3988.5,4025,639.3,-21], pi05:['--weight-dtype f16 --flash-attn',3888.2,3912.1,3905.9,3926.3,641.5,-23], oft:['--weight-dtype f16 --flash-attn',5423.9,5811,5856,6015,618.2,-28], molmo:['--weight-dtype f16 --flash-attn',5891.3,6052.6,6041.8,6199.5,3.8,-22], cosmos:['--weight-dtype f16',30954.8,31347.1,31368.9,31482,187.6,-25] },
    x7ovcpu: { n15:['--flash-attn --mm-prec default',2219.1,2267.3,2269.6,2299.6,527.5,-3] },
    i5: { turbo:['--weight-dtype f16 --flash-attn',357.7,361,359.6,364.8,null,-9], smolvla:['--weight-dtype f16 --flash-attn',2044.6,2064.2,2057.7,2082.8,1274.9,-10], evo1:['--flash-attn --mm-prec default',5061.5,5081.8,5076.1,5105.2,2299.2,-7] },
    r5: { turbo:['--weight-dtype f16 --flash-attn',452.7,453.2,453.1,453.6,null,-5], smolvla:['--weight-dtype f16 --flash-attn',2684.7,2687.5,2687.5,2688.7,1674.1,-14], evo1:['--weight-dtype f16 --flash-attn',6798.7,6813.3,6802.8,6808,3057.5,-8] },
    oryon: { turbo:['--weight-dtype f16 --flash-attn',496.2,508.4,505.8,519.7,null,-14] }
  };

  /* Why a pair has no number, from each report's "Not run" section. The kind picks the cell style:
     na, no path on this backend; oom, ran out of memory; big, not attempted because the weights
     exceed the memory; fail, errors out; nr, not run. */
  var WHY = {
    int2:  ['na',  'No path. The only published BitVLA GGUF is int2-packed, and only CUDA builds load it.'],
    ovop:  ['na',  'No path yet. OpenVINO has no translation for one of Octo-Small’s ops.'],
    oom:   ['oom', 'Does not fit. Loading the weights runs out of device memory.'],
    oomrun:['oom', 'Does not fit. The weights load, but the first prediction runs out of device memory.'],
    big8:  ['big', 'Not attempted. Its 15.1 GB of weights exceed the board’s 8 GB.'],
    big16: ['big', 'Not attempted. Its 15.1 GB of weights do not fit in the 15.3 GiB the board exposes.'],
    ram15: ['big', 'Not attempted. Its 14 GiB of weights do not fit in 15 GiB of RAM.'],
    win16: ['big', 'Not attempted. Its 14 GiB of weights do not fit next to Windows in 16 GB of RAM.'],
    big4:  ['big', 'Not attempted. Its weights need more than the card’s 4 GB.'],
    t2kn15:['oom', 'Does not fit at the defaults. Its BF16 weights load, then a cuBLAS workspace runs out of device memory; explicit F16 weights avoid it.'],
    vqmap: ['nr',  'No result. It failed to map its buffers on the NPU, but only after earlier processes had leaked mappings, and was not retried in a fresh session.'],
    vqjepa:['fail','Fails. A run had not finished after 10 minutes, with the board’s load average near 50.'],
    vqpi0: ['fail','Fails to map its buffers on the NPU (at llama.cpp b11223; not retried this round).'],
    vqbig: ['oom', 'Does not fit. Its 15.1 GB of weights exceed the board’s 14 GiB.'],
    mcnr:  ['nr',  'Not run. This row is from an earlier round; MolmoAct2 and Cosmos3 Policy were measured only on the devices re-run in December 2026.'],
    mo8:   ['big', 'Not attempted. Its 10.1 GB of weights do not fit in the card’s 8 GB.'],
    mo6:   ['big', 'Not attempted. Its 10.1 GB of weights do not fit in the card’s 6 GB.'],
    mo8n:  ['big', 'Not attempted. Its 10.1 GB of weights do not fit in the board’s 8 GB.'],
    co6:   ['oom', 'Does not fit. Its weights alone take 6114 MiB, more than the card’s 6064 MiB.'],
    conano:['oom', 'Does not fit. Its 6.3 GB of weights leave too little of the board’s 7.4 GiB, and the out-of-memory killer ends the process while it loads.'],
    vqmc:  ['oom', 'Does not fit. Its BF16 weights are past the NPU’s mapping limit, even in 256 MiB chunks, in a fresh session.'],
    hexmo: ['oom', 'Does not fit. The NPU session maps about 3 GB, and its 10.1 GB of weights fail to map, even in 256 MiB chunks.'],
    npumo: ['fail','Fails. It did not finish compiling: a single-call trial was stopped after an hour, still in the NPU compiler.']
  };

  var SKIP = {
    rtx3060: { oft:'oom' }, rtx5070l: { oft:'oom', molmo:'mo8' },
    rx9060xt:{ bitvla:'int2' }, a380: { bitvla:'int2', oft:'oomrun', molmo:'mo6', cosmos:'co6' },
    t2000: { n15:'t2kn15', n16:'big4', n17:'big4', pi0:'big4', pi05:'big4', oft:'big4' },
    nx: { oft:'big16' }, nano: { oft:'big8', molmo:'mo8n', cosmos:'conano' }, m4: { bitvla:'int2' },
    b390sycl:{ bitvla:'int2' }, b390ov: { bitvla:'int2', octo:'ovop' },
    hexnpu: { bitvla:'int2', oft:'win16', molmo:'hexmo' }, iq10: { bitvla:'int2' },
    ventunoq: { bitvla:'int2', oft:'vqbig', jepa:'vqjepa', pi0:'vqpi0', adapter:'vqmap', n15:'vqmap',
                n16:'vqmap', n17:'vqmap', pi05:'vqmap', molmo:'vqmc', cosmos:'vqmc' },
    ovnpu: { octo:'ovop', bitvla:'int2', molmo:'npumo' },
    i7: { bitvla:'int2' }, i9: { bitvla:'int2' }, x7cpu: { bitvla:'int2' },
    x7ovcpu: { bitvla:'int2', octo:'ovop' }, i5: { bitvla:'int2', oft:'ram15' },
    r5: { bitvla:'int2', oft:'ram15' }, oryon: { bitvla:'int2', oft:'win16' }
  };

  /* Fixed-input checks from the backend notes: the largest absolute difference in the action chunk
     against the reference the device's chk names, on fixed images, tokens, state and noise. Kept
     as printed; the OpenVINO ones are on the continuous action dims. The notes hold the other
     backends to 2.9e-3. */
  var BAR = 2.9e-3;
  var CHECK = {
    rx9060xt:{ octo:'2.98e-7', turbo:'7.23e-7', jepa:'9.14e-5', adapter:'1.55e-6', n15:'3.35e-4',
               n16:'3.39e-4', n17:'3.86e-4', smolvla:'1.74e-4', pi0:'4.79e-4', pi05:'4.62e-5',
               evo1:'2.11e-6' },
    b390ov:  { turbo:'2.7e-6', jepa:'1.4e-2', adapter:'4.8e-5', n15:'8.1e-4', n16:'2.2e-3', n17:'1.7e-2',
               smolvla:'1.2e-2', pi0:'7.3e-4', pi05:'4.2e-4', oft:'4.1e-5', evo1:'5.8e-5',
               molmo:'5.4e-5', cosmos:'1.5e-2' },
    x7ovcpu: { turbo:'3.1e-6', jepa:'1.4e-3', adapter:'4.7e-5', n15:'4.9e-4', n16:'2.5e-3', n17:'6.6e-4',
               smolvla:'7.6e-4', pi0:'1.3e-4', pi05:'8.2e-5', oft:'4.0e-5', evo1:'5.7e-5',
               molmo:'5.3e-5', cosmos:'5.7e-6' },
    ovnpu:   { turbo:'8.1e-3', jepa:'1.4e-2', adapter:'7.6e-3', n15:'8.8e-3', n16:'4.9e-3', n17:'2.2e-2',
               smolvla:'1.8e-2', pi0:'3.7e-2', pi05:'5.9e-3', oft:'8.1e-4', evo1:'3.8e-2',
               cosmos:'1.9e-2' },
    iq10:    { octo:'5.0e-4', turbo:'3.7e-4', jepa:'2.1e-3', adapter:'3.9e-4', n15:'1.9e-3',
               n16:'9.4e-4', n17:'2.0e-3', smolvla:'7.4e-4', pi0:'7.7e-4', pi05:'4.8e-4', oft:'3.1e-4',
               evo1:'6.2e-4' },
    ventunoq:{ octo:'1.0e-3', turbo:'4.4e-4', smolvla:'5.9e-4', evo1:'8.1e-4' },
    hexnpu:  { octo:'5.2e-4', turbo:'6.0e-4', jepa:'4.8e-3', adapter:'7.0e-4', n15:'1.5e-3',
               n16:'4.1e-4', n17:'1.6e-3', smolvla:'2.0e-3', pi0:'5.6e-3', pi05:'7.1e-4',
               evo1:'4.1e-4' }
  };

  /* What a report says about one pair in particular. */
  var PAIR = {
    'rx9060xt.oft':  'It fits: its BF16 weights take 14.9 GB of the 16 GB. There is no CPU check, ' +
                     'because they exceed the host’s 15.4 GiB of RAM.',
    'rx9060xt.smolvla': 'Keeps its LM weights at F32 under the default precision, as on CUDA, so an ' +
                     'explicit <code>--weight-dtype bf16</code> or <code>f16</code> is slower than the defaults. ' +
                     '<code>--mm-prec default</code> runs its LM GEMMs in BF16 and moves the action chunk.',
    'agx.n17':       'The vision tower runs inside the main graph on this path, so there is no separate ' +
                     'vision time.',
    'b390sycl.n17':  'Its fused graph is opt-in and not in this table: in the previous round, at a 25 W ' +
                     'limit, it ran at 114.0 ms mean against 179.4.',
    'b390ov.oft':    'Its processes gave 1238.6, 1207.4 and 1705.6 ms; it holds 42 GB of device buffers ' +
                     'out of 62 GiB of shared RAM.',
    'b390ov.n15':    'Runs at one of two speeds: its processes gave 100.0, 121.8 and 145.1 ms; the row is ' +
                     'the fast one.',
    'b390ov.pi0':    'π0 alone runs the GPU at F32 inference precision by default, which cost about ' +
                     '2.5× in the previous round: at F16 it ran in 254.6 ms, but its gripper then flips a ' +
                     'step early in one chunk in 48. Its processes gave 756.8, 586.9 and 586.5 ms.',
    'b390ov.n17':    'One of the six fixed chunks flips its gripper a step early, as ggml’s own BF16 run ' +
                     'does on these inputs.',
    'b390ov.smolvla':'One of the six fixed chunks flips its gripper a step early, as ggml’s own BF16 run ' +
                     'does on these inputs.',
    'ovnpu.n17':     'One of the six fixed chunks flips its gripper a step early, as ggml’s own BF16 run ' +
                     'does on these inputs.',
    'ovnpu.smolvla': 'One of the six fixed chunks flips its gripper a step early, as ggml’s own BF16 run ' +
                     'does on these inputs.',
    'hexnpu.turbo':  'Its F32 weights stay F32 at the defaults. Since llama.cpp v1.0.0 that costs nothing ' +
                     'on the NPU; before, it was 4× slower than F16 weights.',
    'hexnpu.jepa':   'Precision-sensitive: its own CPU run on the same F16 weights lands further out, at ' +
                     '8.5×10⁻³.',
    'hexnpu.pi0':    'Precision-sensitive: its own CPU run on the same F16 weights lands further out, at ' +
                     '1.2×10⁻².',
    'hexnpu.pi05':   'Checked against the CPU BF16 run: an F32 reference needs more memory than the ' +
                     '8 GB budget.',
    'hexnpu.n15':    'Checked before flash attention reached the vision tower; the NPU now turns it on ' +
                     'by default, and this was not re-checked.',
    'hexnpu.n16':    'Checked before flash attention reached the vision tower; the NPU now turns it on ' +
                     'by default, and this was not re-checked.',
    'ovnpu.pi0':     'A latency only. On 48 fixed inputs one chunk flips its gripper a step early, as ' +
                     'the GPU plugin at F16 does; the NPU has no F32 mode.',
    'iq10.jepa':     'The defaults leave its LM off flash attention: a served observation lands at ' +
                     '2.2×10⁻³ without it and 6.2×10⁻³ with it. The fastest flags put it back on.',
    'iq10.n17':      'The defaults leave its LM off flash attention, which keeps it at 2.0×10⁻³ at the ' +
                     'same latency; the fastest flags put it back on.',
    'iq10.n15':      'On a served LIBERO observation it lands at 1.2×10⁻², above the bar but closer to ' +
                     'the reference than the CPU at F16 (2.8×10⁻²): sensitive to 16-bit precision, not ' +
                     'miscomputed.',
    'iq10.n16':      'Its SigLIP2 tower keeps F32 weights and its first three blocks’ matmuls run on the CPU, which ' +
                     'brings a served LIBERO observation from 1.0×10⁻² to 8.9×10⁻⁴.',
    'i7.turbo':      'Its min catches boost power at the start of the process and sits about 30% below p50.',
    'i7.jepa':       'Its min catches boost power at the start of the process and sits about 30% below p50.',
    'i7.adapter':    'Its min catches boost power at the start of the process and sits about 30% below p50.',
    'x7cpu.octo':    'Runs at one of two speeds, set by the machine’s state rather than the code.',
    'x7cpu.turbo':   'Runs at one of two speeds, set by the machine’s state rather than the code: this ' +
                     'round’s processes gave 168.1, 170.9 and 179.8 ms.',
    'x7ovcpu.adapter':'The 2D im2col fold cost it about 7% on the CPU plugin at llama.cpp b11223; it is ' +
                     'upstream’s now, with no off switch, and the cost is likely still there.',
    't2000.jepa':    'Its fastest flags, F16 weights, change its action chunk: up to 0.076 on three fixed ' +
                     'inputs.',
    'ventunoq.evo1': 'Fits only with its buffers mapped in 256 MiB chunks ' +
                     '(<code>GGML_HEXAGON_MBUF=256,256</code>).',
    'm4.cosmos':     'A latency only. On 16 fixed inputs its actions differ from the x86 CPU build at F32 by 0.2–0.4, ' +
                     'as on every Arm host and backend; the backends of one host agree to about 10⁻³, so the ' +
                     'difference is in host-side code. On x86 hosts every backend is within 2×10⁻².',
    'agx.cosmos':    'A latency only. On 16 fixed inputs its actions differ from the x86 CPU build at F32 by 0.2–0.4, ' +
                     'as on every Arm host and backend; the backends of one host agree to about 10⁻³, so the ' +
                     'difference is in host-side code. On x86 hosts every backend is within 2×10⁻².',
    'hexnpu.cosmos': 'A latency only. On 16 fixed inputs its actions differ from the x86 CPU build at F32 by 0.2–0.4, ' +
                     'as on every Arm host and backend; the backends of one host agree to about 10⁻³, so the ' +
                     'difference is in host-side code. On x86 hosts every backend is within 2×10⁻².' + ' Flash attention, on by default on the NPU, matters here: with ' +
                     '<code>--flash-attn 0</code> a call takes 25.6 s instead of 14.4 s.',
    'oryon.cosmos':  'A latency only. On 16 fixed inputs its actions differ from the x86 CPU build at F32 by 0.2–0.4, ' +
                     'as on every Arm host and backend; the backends of one host agree to about 10⁻³, so the ' +
                     'difference is in host-side code. On x86 hosts every backend is within 2×10⁻².',
    'b390ov.cosmos': 'Noisy per call: single calls take 1.5 to 4.8 s, so its mean sits well above its min.',
    'b390ov.molmo':  'Loading and compiling it takes about 750 s before the first call.',
    'x7ovcpu.molmo': 'Loading and compiling it takes about 710 s before the first call.'
  };

  /* Cell shading: p50 bins in ms, on a log scale. Six steps of one teal, darker is faster. */
  var BINS = [30, 100, 300, 1000, 3000];
  var LABEL = { na:'n/a', oom:'OOM', big:'too big', fail:'fails', nr:'n/r' };
  var SAY   = { na:'no path', oom:'does not fit', big:'not attempted', fail:'fails', nr:'not run' };

  var dev  = 'agx';
  var mod  = 'n17';
  var sort = 'lat';
  var el   = {};

  /* ---------------- helpers ---------------- */

  function model(id) { for (var i = 0; i < MODELS.length; i++) if (MODELS[i].id === id) return MODELS[i]; return null; }
  function device(id) { for (var i = 0; i < DEVICES.length; i++) if (DEVICES[i].id === id) return DEVICES[i]; return null; }
  function row(d, m) { return (R[d] && R[d][m]) || null; }

  /* The headline: p50, or the minimum where that is all a report gives. */
  function lat(d, m) { var r = row(d, m); return r ? (r[2] != null ? r[2] : r[0]) : null; }

  function why(d, m) {
    var k = SKIP[d] && SKIP[d][m];
    return k ? WHY[k] : (m === 'molmo' || m === 'cosmos' ? WHY.mcnr : ['nr', 'Not run.']);
  }

  /* One decimal, as the reports print, or two where a report gives two (the RTX 5090). */
  function fix(v) { var s = v.toFixed(1); return Math.abs(parseFloat(s) - v) > 1e-9 ? v.toFixed(2) : s; }
  function ms(v) { return v == null ? '<span class="xp-dim">—</span>' : fix(v); }
  function pct(v) { return (v < 0 ? '−' : '+') + Math.abs(v) + '%'; }
  function mib(v) { return v == null ? '<span class="xp-dim">—</span>' : String(Math.round(v)); }
  function short(v) { return v < 100 ? v.toFixed(1) : String(Math.round(v)); }

  function bin(v) { for (var i = 0; i < BINS.length; i++) if (v < BINS[i]) return i; return BINS.length; }

  var SUP = { '-':'⁻', '0':'⁰', '1':'¹', '2':'²', '3':'³', '4':'⁴', '5':'⁵', '6':'⁶', '7':'⁷', '8':'⁸', '9':'⁹' };
  function sci(s) {
    var p = s.split('e');
    if (p.length < 2) return s;
    return p[0] + '×10' + p[1].replace(/./g, function (c) { return SUP[c] || c; });
  }

  function wilson(k, n) {
    var z = 1.959964, p = k / n, d = 1 + z * z / n;
    var c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
    return [Math.round(1000 * (c - h)) / 10, Math.round(1000 * (c + h)) / 10];
  }

  /* Columns for the device table: the latency fields and memory columns this device reports. */
  function columns(d) {
    var p = device(d), out = [], base = [
      { h:'p50', i:2, lat:true }, { h:'p90', i:3 }, { h:'min', i:0, lat:!!p.minOnly }, { h:'vision', i:4 }
    ];
    for (var k = 0; k < p.mem.length; k++) base.push({ h:p.mem[k], i:5 + k, mem:true });
    for (var j = 0; j < base.length; j++) {
      for (var m in R[d]) if (R[d][m][base[j].i] != null) { out.push(base[j]); break; }
    }
    return out;
  }

  function sorted(d) {
    var yes = [], no = [];
    for (var i = 0; i < MODELS.length; i++) (row(d, MODELS[i].id) ? yes : no).push(MODELS[i]);
    yes.sort(function (a, b) {
      if (sort === 'succ') return (b.ok == null ? -1 : b.ok) - (a.ok == null ? -1 : a.ok) || lat(d, a.id) - lat(d, b.id);
      return lat(d, a.id) - lat(d, b.id);
    });
    return { yes: yes, no: no };
  }

  /* ---------------- panes ---------------- */

  function renderMatrix() {
    var out = '<div class="xp-mgrid"><div class="xp-mc"></div>', g = null, i, j;
    for (j = 0; j < MODELS.length; j++)
      out += '<button type="button" class="xp-mh' + (MODELS[j].id === mod ? ' on' : '') +
             '" data-mod="' + MODELS[j].id + '">' + MODELS[j].name + '</button>';

    for (i = 0; i < DEVICES.length; i++) {
      var p = DEVICES[i];
      if (p.group !== g) { g = p.group; out += '<div class="xp-mg">' + g + '</div>'; }
      out += '<button type="button" class="xp-mr' + (p.id === dev ? ' on' : '') + '" data-dev="' + p.id +
             '"><b>' + p.short + '</b><span>' + p.be + '</span></button>';
      for (j = 0; j < MODELS.length; j++) {
        var m = MODELS[j], v = lat(p.id, m.id), sel = (m.id === mod && p.id === dev) ? ' sel' : '';
        var what = m.name + ' on ' + p.name + ' (' + p.be + ')';
        if (v != null) {
          var key = p.minOnly ? 'min ' : 'p50 ';
          out += '<button type="button" class="xp-c b' + bin(v) + (p.minOnly ? ' mo' : '') + sel +
                 '" data-dev="' + p.id + '" data-mod="' + m.id + '" title="' + what + ': ' + key +
                 fix(v) + ' ms">' + short(v) + '</button>';
        } else {
          var w = why(p.id, m.id);
          out += '<button type="button" class="xp-c s-' + w[0] + sel + '" data-dev="' + p.id +
                 '" data-mod="' + m.id + '" title="' + what + ': ' + w[1] + '">' + LABEL[w[0]] + '</button>';
        }
      }
    }
    out += '</div>';

    var ramp = '', ticks = '';
    for (i = 0; i <= BINS.length; i++) ramp += '<span class="b' + i + '"></span>';
    for (i = 0; i < BINS.length; i++)
      ticks += '<span style="left:' + (100 * (i + 1) / (BINS.length + 1)).toFixed(3) + '%">' +
               (BINS[i] < 1000 ? BINS[i] : BINS[i] / 1000 + ' s') + '</span>';
    out += '<div class="xp-key"><div class="xp-scale6"><div class="xp-ramp">' + ramp + '</div>' +
           '<div class="xp-rampt">' + ticks + '</div>' +
           '<p class="xp-slg">p50 at the defaults, ms · darker is faster</p></div>' +
           '<ul class="xp-leg">' +
           '<li><i class="xp-c s-na">n/a</i>no path on this backend</li>' +
           '<li><i class="xp-c s-oom">OOM</i><i class="xp-c s-big">too big</i>does not fit</li>' +
           '<li><i class="xp-c s-nr">n/r</i>not run</li>' +
           '<li><i class="xp-c b2 mo">20.8</i>min only</li></ul></div>' +
           '<p class="xp-cap">Engine latency from <code>vla-bench</code>: <code>predict()</code> timed in ' +
           'process on synthetic inputs, with no transport, simulator or task. Each cell is the p50 of 20 ' +
           'timed calls after 3 warmups, from the fastest of three processes, at the default runtime ' +
           'flags. Click a cell, a device or a model.</p>';
    el.matrix.innerHTML = out;
  }

  function renderModel() {
    var m = model(mod), p = device(dev), r = row(dev, mod), i;
    var out = '<div class="xp-mname">' + m.name + '</div>' +
              '<div class="xp-mhead">' + m.head + (m.steps > 1 ? ' · ' + m.steps + ' steps' : '') + ' · ' +
              m.views + ' × ' + m.input + ' px · ' + m.chunk + '-action chunk</div>';

    /* LIBERO-Object, 200 episodes: success with its Wilson interval. */
    if (m.ok == null) {
      out += '<div class="xp-sec">LIBERO-Object</div>' +
             '<p class="xp-nm">No success rate yet: the LIBERO report has not run it.</p>';
    } else {
    var rate = m.ok / 2, ci = wilson(m.ok, 200);
    out += '<div class="xp-sec">LIBERO-Object · 200 episodes</div>' +
           '<div class="xp-scale"><div class="xp-track">' +
           '<span class="xp-fill" style="width:' + rate + '%"></span></div>' +
           '<div class="xp-whisk"><span style="left:' + ci[0] + '%;right:' + (100 - ci[1]) + '%"></span></div>' +
           '<div class="xp-ticks"><span>0</span><span>50</span><span>100%</span></div>' +
           '<p class="xp-slg">bar: success · caps: 95% interval</p></div>' +
           '<table class="xp-kv"><tbody>' +
           '<tr><td>success</td><td><b>' + m.ok + '/200</b> · ' + rate.toFixed(1) + '% ' +
           '<span class="xp-dim">[' + ci[0].toFixed(1) + ', ' + ci[1].toFixed(1) + ']</span></td></tr>' +
           '<tr><td>replay</td><td>' + m.replay + ' of ' + m.chunk + ' actions per query</td></tr>';
    out += '</tbody></table>';
    if (m.suites) {
      out += '<div class="xp-sub">four LIBERO suites, %</div><table class="xp-suites"><thead><tr>';
      for (i = 0; i < SUITES.length; i++) out += '<th>' + SUITES[i] + '</th>';
      out += '</tr></thead><tbody><tr>';
      for (i = 0; i < SUITES.length; i++) out += '<td class="xp-num">' + m.suites[i].toFixed(1) + '</td>';
      out += '</tr></tbody></table>';
    }
    out +=
           '<p class="xp-fn">On the RTX 3090 at the defaults, through the server and the LIBERO ' +
           'simulator. Success belongs to the checkpoint; it was not re-run on other devices.</p>';
    }

    /* This model on the selected device. */
    out += '<div class="xp-sec">on ' + p.name + ' · ' + p.be + '</div>';
    if (!r) {
      var w = why(dev, mod);
      out += '<p class="xp-nm' + (w[0] === 'na' || w[0] === 'nr' ? '' : ' bad') + '">' + w[1] + '</p>';
    } else {
      var kv = [['p50', 2, 'ms'], ['p90', 3, 'ms'], ['min', 0, 'ms'], ['mean', 1, 'ms'], ['vision', 4, 'ms']];
      for (i = 0; i < p.mem.length; i++) kv.push([p.mem[i], 5 + i, 'MiB']);
      out += '<table class="xp-kv"><tbody>';
      for (i = 0; i < kv.length; i++) {
        var v = r[kv[i][1]];
        if (v == null) continue;
        out += '<tr><td>' + kv[i][0] + ' <span class="xp-dim">(' + kv[i][2] + ')</span></td>' +
               '<td class="xp-num' + (kv[i][1] === (p.minOnly ? 0 : 2) ? ' ours' : '') + '">' +
               (kv[i][2] === 'MiB' ? mib(v) : ms(v)) + '</td></tr>';
      }
      out += '</tbody></table>';

      var t = T[dev] && T[dev][mod];
      out += '<div class="xp-sub">fastest flags</div>';
      if (p.minOnly) out += '<p class="xp-nm">No flag screen reported.</p>';
      else if (!t) out += '<p class="xp-nm">The defaults are the fastest flag set here.</p>';
      else out += '<p class="xp-flags"><code>' + t[0] + '</code></p>' +
                  '<table class="xp-kv"><tbody><tr><td>p50 <span class="xp-dim">(ms)</span></td>' +
                  '<td class="xp-num">' + ms(t[3]) + '</td></tr><tr><td>mean against defaults</td>' +
                  '<td class="xp-num">' + pct(t[6]) + '</td></tr></tbody></table>' +
                  '<p class="xp-fn">These flags can move the action chunk, so the success rate above ' +
                  'does not carry over to them.</p>';

      var c = CHECK[dev] && CHECK[dev][mod];
      if (c) {
        var over = parseFloat(c) > BAR;
        out += '<div class="xp-sub">fixed-input check</div>' +
               '<table class="xp-kv"><tbody><tr><td>max |Δ|</td><td class="xp-num' + (over ? ' bad' : '') +
               '">' + sci(c) + '</td></tr></tbody></table>' +
               '<p class="xp-fn">Action chunk from ' + p.chk + '.' +
               (over ? ' Above the 2.9×10⁻³ bar the backend notes hold the others to.' : '') + '</p>';
      }
    }
    var pn = PAIR[dev + '.' + mod];
    if (pn) out += '<p class="xp-fn">' + pn + '</p>';
    out += '<p class="xp-note">' + m.note + '</p>';
    el.model.innerHTML = out;
  }

  function renderTable() {
    var p = device(dev), cols = columns(dev), r = sorted(dev), t = T[dev] || {}, i, j;
    var tuned = !p.minOnly, max = 0;
    for (i = 0; i < r.yes.length; i++) max = Math.max(max, lat(dev, r.yes[i].id));

    var out = '<div class="xp-dhead"><b>' + p.name + '</b><i class="xp-b ' + p.tag + '">' + p.be +
              '</i><span>' + p.sub + ' · measured ' + p.date + '</span></div>' +
              '<table><thead><tr><th>Model</th>';
    for (i = 0; i < cols.length; i++)
      out += '<th>' + cols[i].h + '<span class="xp-u"> ' + (cols[i].mem ? 'MiB' : 'ms') + '</span></th>';
    if (tuned) out += '<th title="Change in mean from the fastest flag set">tuned<span class="xp-u"> Δ</span></th>';
    out += '<th class="xp-barh">' + (p.minOnly ? 'min' : 'p50') + '</th></tr></thead><tbody>';

    for (i = 0; i < r.yes.length; i++) {
      var m = r.yes[i], v = R[dev][m.id];
      out += '<tr data-mod="' + m.id + '" tabindex="0"' + (m.id === mod ? ' class="xp-sel"' : '') + '><th>' + m.name + '</th>';
      for (j = 0; j < cols.length; j++)
        out += '<td class="xp-num' + (cols[j].lat ? ' ours' : '') + '">' +
               (cols[j].mem ? mib(v[cols[j].i]) : ms(v[cols[j].i])) + '</td>';
      if (tuned)
        out += '<td class="xp-num"' + (t[m.id] ? ' title="' + t[m.id][0] + '">' + pct(t[m.id][6]) :
               '><span class="xp-dim">—</span>') + '</td>';
      var w = Math.max(2, Math.round(100 * lat(dev, m.id) / max));
      out += '<td class="xp-bar"><span style="width:' + w + '%"></span></td></tr>';
    }

    for (i = 0; i < r.no.length; i++) {
      var n = r.no[i], k = why(dev, n.id);
      out += '<tr class="xp-none' + (n.id === mod ? ' xp-sel' : '') + '" data-mod="' + n.id + '" tabindex="0"' +
             '><th>' + n.name + '</th><td colspan="' + (cols.length + (tuned ? 2 : 1)) + '">' + k[1] + '</td></tr>';
    }

    out += '</tbody></table><p class="xp-fn">' + p.note + '</p>';
    if (tuned) out += '<p class="xp-fn"><b>tuned Δ</b> is the change in mean latency from the fastest ' +
                      'flag set that beats the defaults by more than 3%, among flash attention, matmul ' +
                      'precision and F16 or BF16 weights. Hover it for the flags.</p>';
    el.table.innerHTML = out;
  }

  function renderVerdict() {
    var m = model(mod), p = device(dev), r = row(dev, mod), out;

    if (!r) {
      var w = why(dev, mod);
      out = '<b>' + m.name + ' on ' + p.name + ' (' + p.be + '): ' + SAY[w[0]] + '.</b>' +
            '<span class="xp-vsub">' + w[1] + '</span>';
    } else if (p.minOnly) {
      out = '<b>' + m.name + ' on ' + p.name + ': ' + fix(r[0]) + ' ms at best.</b>' +
            '<span class="xp-vsub">contributed number · minimum over five rounds · no p50 reported</span>';
    } else {
      var v = r[2], t = T[dev] && T[dev][mod], bits = [];
      bits.push((1000 / v).toFixed(1) + ' predictions per second');
      bits.push(m.chunk + '-action chunk');
      for (var k = 0; k < p.mem.length; k++)
        if (r[5 + k] != null) bits.push(Math.round(r[5 + k]) + ' MiB ' + p.mem[k]);
      out = '<b>' + m.name + ' on ' + p.name + ' (' + p.be + '): ' + v.toFixed(1) + ' ms p50.</b>' +
            '<span class="xp-vsub">' + bits.join(' · ') + '</span>';
      if (t)
        out += '<span class="xp-vnote">With <code>' + t[0] + '</code>: ' + t[3].toFixed(1) + ' ms p50, ' +
               pct(t[6]) + ' mean, on numerics that can move the action chunk.</span>';
    }
    if (m.ok != null) out += '<span class="xp-vnote">LIBERO-Object: ' + m.ok + ' of 200 on the RTX 3090.</span>';
    el.verdict.innerHTML = out;
  }

  function render() {
    renderMatrix(); renderModel(); renderTable(); renderVerdict();
    var sb = document.querySelectorAll('#xp-app [data-sort]');
    for (var i = 0; i < sb.length; i++)
      sb[i].setAttribute('aria-pressed', sb[i].dataset.sort === sort ? 'true' : 'false');
  }

  /* ---------------- wiring ---------------- */

  function init() {
    var root = document.getElementById('xp-app');
    if (!root) return;
    ['matrix', 'model', 'table', 'verdict'].forEach(function (k) {
      el[k] = root.querySelector('[data-pane="' + k + '"]');
    });

    /* Re-rendering replaces the panes, so put focus back on the control that was used. */
    function again(sel) {
      render();
      var n = sel && root.querySelector(sel);
      if (n) n.focus({ preventScroll: true });
    }

    root.addEventListener('click', function (e) {
      var c = e.target.closest('button.xp-c');
      if (c) { dev = c.dataset.dev; mod = c.dataset.mod;
               return again('button.xp-c[data-dev="' + dev + '"][data-mod="' + mod + '"]'); }
      var d = e.target.closest('[data-dev]');
      if (d) { dev = d.dataset.dev; return again('.xp-mr[data-dev="' + dev + '"]'); }
      var m = e.target.closest('[data-mod]');
      if (m) { mod = m.dataset.mod;
               return again((m.tagName === 'TR' ? 'tr' : '.xp-mh') + '[data-mod="' + mod + '"]'); }
      var sb = e.target.closest('[data-sort]');
      if (sb) { sort = sb.dataset.sort; return again('[data-sort="' + sort + '"]'); }
    });

    root.addEventListener('keydown', function (e) {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      var r = e.target.closest('tr[data-mod]');
      if (r) { e.preventDefault(); mod = r.dataset.mod; again('tr[data-mod="' + mod + '"]'); }
    });

    render();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
