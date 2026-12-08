"""Recheck the common initial state and the B/C gradient separation before B."""
from common_v2 import SHARED, configure_device, write_json
from preflight_v2 import gradient_gate, matching_start


if __name__ == "__main__":
    configure_device()
    initial = matching_start()
    proof = gradient_gate()["proof"]
    assert proof["loss_abs"] < 1e-6 and proof["raw_cross_step"]["B"] == {"window": 0., "terminal": 0.}
    write_json(SHARED / "B_start_parity.json", dict(status="PASS", initial=initial, gradient=proof))
