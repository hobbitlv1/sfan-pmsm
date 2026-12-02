#!/bin/bash
# run_validate.sh <build> <model file> <profile> <batches> <tag>: one on-target validation run with ST's host tool, statistics declined
set -u
S="$1"; build="$2"; model="$3"; profile="$4"; batches="$5"; tag="$6"
R=/Applications/ST/STEdgeAI/4.1
V="$S/npu/work/val/${build}_${tag}"
rm -rf "$V"; mkdir -p "$V"; cd "$V" || exit 9
date '+start %H:%M:%S' > run_times.txt
printf 'n\n' | "$R/Utilities/macarm/stedgeai" validate --target stm32n6 --mode target -d serial:/dev/cu.usbmodem11102:921600 \
  --input-data-type float32 --output-data-type float32 --inputs-ch-position chfirst \
  --st-neural-art "${profile}@$S/npu/work/profiles/profiles.json" --name network --c-api st-ai \
  --model "$model" --workspace ws --output out -b "$batches" > validate.log 2>&1
rc=$?
date '+end %H:%M:%S' >> run_times.txt
echo "exit $rc" >> run_times.txt
rm -rf "$V/ws"
exit $rc
