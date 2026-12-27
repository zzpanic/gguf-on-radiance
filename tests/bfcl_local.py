"""bfcl_local.py ARGS...: BFCL's own command line with one more model, `local-FC`: the server named by OPENAI_BASE_URL and BFCL_SERVED. bfcl-eval stays as installed.
`bfcl_local.py ids N` writes the list of the first N problems of simple_python, for `generate --run-ids`.

The server returns parsed OpenAI tool calls, so BFCL's stock OpenAI handler tests the whole path a client uses. Two settings matter:
- underscore_to_dot: the handler turns "." in a function's name into "_", and only this flag tells the checker so. Without it most calls look wrong.
- the reasoning effort and a cap go with every request: the handler sends neither, and the server's defaults would then be part of the score."""
import json, os, sys
import bfcl_eval.constants.model_config as mc


class Pinned(mc.OpenAICompletionsHandler):
    def generate_with_backoff(self, **kw):
        kw.setdefault("reasoning_effort", "medium"); kw.setdefault("max_completion_tokens", 8192)
        return super().generate_with_backoff(**kw)


mc.MODEL_CONFIG_MAPPING["local-FC"] = mc.ModelConfig(model_name=os.environ["BFCL_SERVED"], display_name="local", url="", org="local", license="", model_handler=Pinned,
                                                     input_price=None, output_price=None, is_fc_model=True, underscore_to_dot=True)
if sys.argv[1:2] == ["ids"]:
    from bfcl_eval.constants.eval_config import TEST_IDS_TO_GENERATE_PATH
    json.dump({"simple_python": [f"simple_python_{i}" for i in range(int(sys.argv[2]))]}, open(TEST_IDS_TO_GENERATE_PATH, "w"))
else:
    from bfcl_eval.__main__ import cli
    cli()
