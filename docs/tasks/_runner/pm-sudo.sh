#!/bin/sh
# Runs powermetrics as root, asking the owner's password through a GUI dialog (no password stored anywhere).
# Usage: docs/tasks/_runner/pm-sudo.sh --samplers gpu_power,thermal,cpu_power -i 200 -o /tmp/idxl/pm.txt
DIR=$(cd "$(dirname "$0")" && pwd)
SUDO_ASKPASS="$DIR/askpass-powermetrics.sh" exec sudo -A /usr/bin/powermetrics "$@"
