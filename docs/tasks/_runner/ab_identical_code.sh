#!/bin/zsh
S=/private/tmp/claude-501/-Users-shibuka-Projetos-llm-homelab/32d1ebf4-084d-4536-894a-d484cd01315c/scratchpad
export LLMH_PACK=$HOME/.cache/llm-homelab/pack-aligned
met(){ python3 - "$1" <<'PY'
import json,sys
r=sys.argv[1]+'/docs/tasks/TASK-003-artifacts/'
def g(f,k):
  try: return round(json.load(open(r+f))['metrics'][k],3)
  except Exception as e: return None
print({'q4':g('bench_V1.json','V1.qmv_q4_8192x2048_gbps'),'q8lm':g('bench_V1.json','V1.qmv_q8_lm_head_gbps'),'v7':g('bench_V7.json','V7.qsa_decode_layer_us_kL1k'),'dec':g('bench_V11b.json','V9.metal.decode_tok_s'),'beff':g('bench_V11b.json','V11b.metal.beff_gbps')})
PY
}
run(){ cd $1/engine; for t in v1_qmv v7_qsa v11b_fused; do lockf -k /tmp/llmh-pack.lock cargo test --release -p gpu --test $t -- --ignored --nocapture > $S/ab-$2-$t.out 2>&1 || echo "$2 $t FAILED"; done; echo "$2 $(met $1)"; }
for i in 1 2; do run $S/wt-pre14 "OLD#$i"; run /Users/shibuka/Projetos/llm-homelab "NEW#$i"; done
