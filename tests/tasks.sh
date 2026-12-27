#!/bin/bash
# tests/tasks.sh OUT: real tasks on the server at 127.0.0.1:5810, one side of a comparison: BFCL's tool calls (eight single-turn categories, 1,354 problems) and
# GSM8K's maths questions (1,319, five worked examples, as a chat). Greedy, reasoning effort medium, at most 8,192 tokens an answer, two at a time.
# Then compare two sides question by question: tests/tasks_report.py OUT_A OUT_B. An OUT that holds answers already goes on where it stopped.
#   LM_EVAL_DIR  a directory with venv/bin/lm-eval (lm-eval 0.4.x)      BFCL_VENV  a virtual environment with bfcl-eval (and soundfile)
#   LIMIT=N      the first N of each only, to try it out                 THREADS    2: never more than the server's max-num-seqs
#   ONLY=bfcl|gsm8k
set -u
here=$(cd "$(dirname "$0")/.." && pwd); [ $# = 1 ] || { sed -n '2,8p' "$0"; exit 2; }
mkdir -p "$1"; out=$(realpath "$1"); base=http://127.0.0.1:5810/v1; n=${THREADS:-2}; rc=0
m=$(curl -sf -m 5 $base/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])') || { echo "tasks: no server at $base"; exit 1; }
if [ "${ONLY:-bfcl}" = bfcl ]; then
  export BFCL_PROJECT_ROOT=$out/bfcl OPENAI_BASE_URL=$base OPENAI_API_KEY=none BFCL_SERVED=$m; mkdir -p "$BFCL_PROJECT_ROOT"
  c="simple_python,multiple,parallel,live_simple,live_parallel,live_parallel_multiple,live_relevance,irrelevance"
  py=${BFCL_VENV:?set BFCL_VENV to a virtual environment with bfcl-eval}/bin/python; b=("$py" "$here/tests/bfcl_local.py")
  ids=(); if [ -n "${LIMIT:-}" ]; then c=simple_python; "$py" "$here/tests/bfcl_local.py" ids "$LIMIT" || exit 1; ids=(--run-ids); fi
  (cd "$out" && "${b[@]}" generate --model local-FC --test-category "$c" --num-threads "$n" --temperature 0 "${ids[@]}") > "$out/bfcl-generate.log" 2>&1 || rc=1
  e=$(grep -rho 'Error during inference' "$out/bfcl/result" 2>/dev/null | wc -l); [ "$e" = 0 ] || { echo "BFCL: $e answers are errors of the server or the client"; rc=1; }
  (cd "$out" && "${b[@]}" evaluate --model local-FC --test-category "$c" ${LIMIT:+--partial-eval}) > "$out/bfcl-evaluate.log" 2>&1 || rc=1
fi
if [ "${ONLY:-gsm8k}" = gsm8k ]; then
  "${LM_EVAL_DIR:?set LM_EVAL_DIR to the directory holding venv/bin/lm-eval}/venv/bin/lm-eval" --model local-chat-completions \
    --model_args "model=$m,base_url=$base/chat/completions,num_concurrent=$n,max_retries=3,tokenized_requests=False,timeout=1800" --tasks gsm8k --num_fewshot 5 --apply_chat_template \
    --fewshot_as_multiturn ${LIMIT:+--limit "$LIMIT"} --gen_kwargs "max_gen_toks=8192,do_sample=False,temperature=0.0,reasoning_effort=medium,until=<|im_end|>" --use_cache "$out/gsm8k-cache" \
    --batch_size 1 --log_samples --output_path "$out/gsm8k" > "$out/gsm8k.log" 2>&1 || rc=1
fi
[ $rc = 0 ] && echo "tasks: $out done" || echo "tasks: FAILED, see the logs in $out"; exit $rc
