#!/bin/bash
set -euo pipefail

mkdir -p /var/run/munge /var/lib/slurm /var/lib/slurmd /var/log/slurm /data/jobs
chown -R slurm:slurm /var/lib/slurm /var/lib/slurmd /var/log/slurm || true
chown munge:munge /var/run/munge || true

if [[ ! -f /etc/munge/munge.key ]]; then
  /usr/sbin/create-munge-key -f
  chown munge:munge /etc/munge/munge.key
  chmod 400 /etc/munge/munge.key
fi

# Munge must be up before slurmctld when using auth/munge
if ! pgrep -x munged >/dev/null; then
  runuser -u munge -- /usr/sbin/munged -f
fi

# Wait for munge socket
for i in $(seq 1 30); do
  [[ -S /var/run/munge/munge.socket ]] && break
  sleep 0.2
done

# Match Node line to what slurmd will report (configured RealMemory/CPUs must not exceed discovery).
SLURM_CFG=$(/usr/sbin/slurmd -C 2>/dev/null | head -1 || true)
REAL_MEM=$(echo "$SLURM_CFG" | sed -n 's/.*RealMemory=\([0-9][0-9]*\).*/\1/p')
CPUS=$(echo "$SLURM_CFG" | sed -n 's/.*CPUs=\([0-9][0-9]*\).*/\1/p')
CORES=$(echo "$SLURM_CFG" | sed -n 's/.*CoresPerSocket=\([0-9][0-9]*\).*/\1/p')
THREADS=$(echo "$SLURM_CFG" | sed -n 's/.*ThreadsPerCore=\([0-9][0-9]*\).*/\1/p')
[[ -n "$REAL_MEM" ]] || REAL_MEM=4096
[[ -n "$CPUS" ]] || CPUS=1
[[ -n "$CORES" ]] || CORES=1
[[ -n "$THREADS" ]] || THREADS=1
sed -i \
  -e "s/REPLACE_MEM/${REAL_MEM}/g" \
  -e "s/REPLACE_CPUS/${CPUS}/g" \
  -e "s/REPLACE_CORES/${CORES}/g" \
  -e "s/REPLACE_THREADS/${THREADS}/g" \
  /etc/slurm/slurm.conf

if ! pgrep -x slurmctld >/dev/null; then
  /usr/sbin/slurmctld
fi
if ! pgrep -x slurmd >/dev/null; then
  /usr/sbin/slurmd
fi

# Wait until controller answers
for i in $(seq 1 60); do
  if scontrol ping 2>/dev/null | grep -q UP; then
    break
  fi
  sleep 0.5
done

echo "Slurm mini-cluster ready. Try: sinfo && cd /data/jobs && sbatch --wrap=hostname"
exec tail -f /dev/null
