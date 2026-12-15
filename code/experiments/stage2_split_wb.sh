#!/usr/bin/env bash
# Stage 2: give WB-MMD its own runner while the runner "Raw-MMD,WB-MMD" works through Raw-MMD, and stop
# that runner once every Raw-MMD record of stage 2 exists, so it does not repeat the WB-MMD jobs.
# analyze.load drops duplicate records, so an overlap costs time and changes no result.
set -u
PY="${PY:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=../results
echo "$(date +%H:%M) stage 2: WB-MMD runner split off" >> $R/gpu_campaign.log
"$PY" experiments/bench.py run --bench dev2 --mode top --dets WB-MMD --workers 3 > $R/stage2_wb.log 2>&1 &
need=$("$PY" -c "import json; print(48 * len(json.load(open('$R/stage2_configs.json'))['Raw-MMD']))")
while true; do
  n=$("$PY" - <<'PYEOF'
import json
seen = set()
for line in open("../results/raw/dev2__top.jsonl", encoding="utf-8"):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if r.get("det") == "Raw-MMD" and "error" not in r:
        seen.add((r["cfg"], r["stream"], r["kind"], str(r["psi"]), r["seed"]))
print(len(seen))
PYEOF
)
  if [ "$n" -ge "$need" ]; then
    powershell -NoProfile -Command "\$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\"; \$t = @(\$p | Where-Object { \$_.CommandLine -match '--dets Raw-MMD,WB-MMD' } | ForEach-Object ProcessId); \$k = @(\$p | Where-Object { \$t -contains \$_.ParentProcessId } | ForEach-Object ProcessId); \$g = @(\$p | Where-Object { \$k -contains \$_.ParentProcessId } | ForEach-Object ProcessId); foreach (\$i in (\$t + \$k + \$g)) { taskkill /F /PID \$i | Out-Null }"
    echo "$(date +%H:%M) stage 2: Raw-MMD complete ($n records); joint runner stopped" >> $R/gpu_campaign.log
    break
  fi
  sleep 60
done
wait
echo "$(date +%H:%M) stage 2: WB-MMD runner finished" >> $R/gpu_campaign.log
