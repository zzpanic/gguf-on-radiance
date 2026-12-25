"""lcb_box.py export DATA OUT.json | score DATA ANSWERS.jsonl OUT.json      LiveCodeBench's own prompt, code extraction and evaluator, called
directly (its runner needs torch, and its client can't send a reasoning effort). Runs in the sealed container of lcb.sh: `score` executes code
the model wrote. DATA is code_generation_lite's test6.jsonl, the 175 problems release_v6 added; PYTHONPATH holds LiveCodeBench."""
import json, os, sys, types
sys.modules["datasets"] = types.SimpleNamespace(load_dataset=None)   # imported there, not needed: the file is read here
sys.modules["anthropic"] = types.SimpleNamespace(HUMAN_PROMPT="", AI_PROMPT="")
from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
from lcb_runner.lm_styles import LMStyle
from lcb_runner.prompts.code_generation import get_generic_question_template_answer
from lcb_runner.utils.extraction_utils import extract_code

WHY = {-1: "evaluator gave up", -2: "wrong answer", -3: "too slow", -4: "crashed", False: "failed a test", None: "no result"}   # testing_util.py's codes: a run ends at its first failure
def main():
    P = sorted((CodeGenerationProblem(**json.loads(l)) for l in open(sys.argv[2])), key=lambda p: p.question_id)
    assert len(P) == 175 and len({p.question_id for p in P}) == 175, f"{len(P)} problems, 175 wanted"
    if sys.argv[1] == "export":
        json.dump([{"id": p.question_id, "difficulty": p.difficulty.value, "platform": p.platform.value, "month": p.contest_date.strftime("%Y-%m"), "prompt": get_generic_question_template_answer(p)} for p in P], open(sys.argv[3], "w")); return
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    A = {}
    for l in open(sys.argv[3]): r = json.loads(l); A[r["id"]] = r
    P = [p for p in P if p.question_id in A]; code = [extract_code(A[p.question_id]["content"] or "", LMStyle.OpenAIChat) for p in P]
    # as many at once as the machine has cores: with LiveCodeBench's 12 on 4 cores a right answer could miss its 6 s a test
    _, res, _ = codegen_metrics([p.get_evaluation_sample() for p in P], [[c] for c in code], k_list=[1], num_process_evaluate=int(os.environ.get("LCB_PROCS", os.cpu_count())), timeout=6)
    out = {p.question_id: {"solved": bool(all(x > 0 for x in res[i][0])), "code": bool(code[i]), "difficulty": p.difficulty.value, "month": p.contest_date.strftime("%Y-%m"),
                             "why": WHY.get(res[i][0][-1] if res[i][0] else None, "failed a test")} for i, p in enumerate(P)}
    json.dump(out, open(sys.argv[4], "w")); print(f"{sum(v['solved'] for v in out.values())} of {len(out)} solved")
if __name__ == "__main__": main()
