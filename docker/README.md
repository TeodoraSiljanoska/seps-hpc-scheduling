# Slurm in Docker (optional)

A single container runs real Slurm daemons (Ubuntu 22.04, Slurm 21.08, Munge): `slurmctld`
and `slurmd` on one host, the three partitions of the simulated cluster (`compute`,
`accelerator`, `highmem`) and a GPU GRES definition (`gpu:b200`, Count=8). It is meant
for checking job-submission interfaces, `slurm.conf` and GRES configuration. **All results
in the paper come from the Python discrete-event simulator** (`python3 -m src.main`), not
from this container.

```bash
cd docker
docker compose up -d --build
docker compose exec slurm-mini bash -lc "sinfo && cd /data/jobs && sbatch --wrap=hostname && sleep 2 && cat slurm-*.out"
```

At start-up the entrypoint reads the container's CPU and memory with `slurmd -C` and writes
them into `slurm.conf`, so the node registers correctly inside Docker's resource limits.

Optional: the UBCCR Slurm Simulator image (`nsimakov/slurm_sim:v3.0`, about 6 GB, amd64):

```bash
docker compose --profile ubccr up -d
docker compose --profile ubccr exec ubccr-slurm-sim bash
```
