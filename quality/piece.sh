#!/bin/bash
# piece.sh <cmd>: runs a restartable command in pieces of about 2 minutes. Each piece passes the gate, then takes the shared CPU lock.
# The command stops itself at a saved point after VAI_BUDGET seconds, with exit code 75. The timeout is only a safety net.
L=${VAI_LOCKS:?folder of the two lock files}
export VAI_BUDGET=${VAI_BUDGET:-100}
while :; do
  flock -x $L/cpu.gate true && flock -s $L/cpu.lock timeout 300 "$@"; r=$?
  [ $r -eq 75 ] || break
done
exit $r
