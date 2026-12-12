"""Extend the graph runner after applying the sibling projection-codec patch."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
anchor = '                proj_hook.mode = "stock"\n'
assert source.count(anchor) == 1
source = source.replace(anchor, anchor + '''                import body_trace
                with body_trace.instrument(self.model_runner.model):
                    self.backend.capture_one(
                        dataclasses.replace(shape_key, logits_variant="race-trace"),
                        body_trace.traced(run_once), capture_inputs=None,
                        post_warmup_hook=post_warmup_hook,
                    )
''')
anchor = 'if mode in ("packed","dense","audit"):'
assert source.count(anchor) == 1
source = source.replace(anchor, 'if mode in ("packed","dense","audit","trace"):')
anchor = '            if mode == "audit":'
assert source.count(anchor) == 1
path.write_text(source.replace(anchor, '''            if mode == "trace":
                import body_trace
                body_trace.record()
''' + anchor))
