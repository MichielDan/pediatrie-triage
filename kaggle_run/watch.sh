#!/bin/zsh
# Poll Kaggle notebooks (suffixes given as arguments, e.g. `a b`) every 5 min; when one finishes (complete, error or
# cancelled) download its output with kaggle_tool.py fetch and stop, so whoever started this can react to it.
cd "$(dirname "$0")/.." || exit 1
source /Volumes/LL-SSD/venvs/pediatrie/bin/activate
while true; do
  for k in "$@"; do
    s=$(kaggle kernels status "larslagauw/pediatrie-triage-run-$k" 2>&1)
    echo "$(date '+%d/%m %H:%M') $k: ${s##* }"
    case "$s" in
      *COMPLETE*|*ERROR*|*CANCEL*) python kaggle_run/kaggle_tool.py fetch --kernel "$k"; echo "FINISHED $k: ${s##* }"; exit 0 ;;
    esac
  done
  sleep 300
done
