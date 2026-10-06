# Self-contained mini Slurm (real slurmctld + slurmd, single container).
# Build:  docker compose build
# Run:    docker compose up -d
# Shell:  docker compose exec slurm-mini bash

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV SLURM_CONF=/etc/slurm/slurm.conf

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        slurm-wlm \
        slurm-client \
        munge \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /etc/slurm /etc/munge /var/lib/slurm /var/lib/slurmd /data/jobs \
    && chown slurm:slurm /var/lib/slurm /var/lib/slurmd

COPY slurm-mini/slurm.conf /etc/slurm/slurm.conf
COPY slurm-mini/gres.conf /etc/slurm/gres.conf
COPY slurm-mini/docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

WORKDIR /data/jobs
EXPOSE 6817 6818

ENTRYPOINT ["/docker-entrypoint.sh"]
