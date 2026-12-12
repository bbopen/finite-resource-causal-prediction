"""Exercise the certificate and encoder independently of Python assertion settings."""
import json
from pathlib import Path
from encoder import CompiledSensor
from verify import verify


def rejects(f):
    try:
        f()
    except ValueError:
        return
    raise RuntimeError("Accepted an invalid input")


witness = json.loads(Path(__file__).with_name("witness.json").read_text())
sensor = CompiledSensor(witness)
rejects(lambda: verify({**witness, "load_sites": witness["load_sites"][:-1]}))
rejects(lambda: verify({**witness, "side": 2**19}))
rejects(lambda: verify({**witness, "denominator": 0.5}))
rejects(lambda: sensor.encode(lambda _: 1025))
rejects(lambda: sensor.encode(lambda _: True))
rejects(lambda: sensor.decode(0.5))
print("Rejected all six invalid certificate and codec inputs.")
