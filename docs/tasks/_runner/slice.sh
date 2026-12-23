#!/bin/bash
# usage: slice.sh SLICE WMODEL JMODEL   (runs worker->judge->retry for one slice)
source ~/Projetos/llm-homelab/docs/tasks/_runner/lib.sh
run_slice "$@"
