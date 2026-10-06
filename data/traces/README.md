# Workload trace

`pwa_default.swf` is the cleaned NASA Ames iPSC/860 log from the
[Parallel Workloads Archive](https://www.cs.huji.ac.il/labs/parallel/workload/)
(`NASA-iPSC-1993-3.1-cln.swf`, 18,239 jobs, October–December 1993). It is included
unmodified so that the experiments can be reproduced without network access;
its SWF header gives the provenance and the cleaning filter.

- Source: https://www.cs.huji.ac.il/labs/parallel/workload/l_nasa_ipsc/
- MD5: `186490cdb631a453e81a5c57b246a284`
- Log contributor (as acknowledged in the header): Bill Nitzberg, NASA Ames Research Center.

The trace is distributed under the terms of the Parallel Workloads Archive, not under
the MIT licence of this repository. If you use it, please cite:

> D. G. Feitelson, D. Tsafrir and D. Krakov, "Experience with using the Parallel
> Workloads Archive," *Journal of Parallel and Distributed Computing*, vol. 74, no. 10,
> pp. 2967–2982, 2014.

## How the experiments use it

`src/pwa_swf.py` reads the first 3,000 jobs and applies the mapping described in the paper:
submission times are compressed by 0.025 and processor requests are scaled by 56
(capped at 512 cores and at the capacity of the assigned partition). The semantic
attributes (category, partition, user profile, MPI-intensity weight), the GPU requests
of accelerator jobs and the inflated wall-time requests are synthetic. They are derived
deterministically from each job's ID, so every seed sees the same workload.

## Downloading it again

`scripts/fetch_pwa_trace.sh` downloads the same file into this folder. If the archive
server returns an HTML block page (this happens from some networks), download the file
manually from the page above, decompress it and save it here as `pwa_default.swf`.
Only if every download fails does the script fall back to `scripts/write_fallback_swf.py`,
which writes a synthetic file in SWF syntax. That file is **not** the trace used in the paper.
