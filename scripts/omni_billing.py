"""Read the Modal meter around an isolated evaluation without starting any compute."""
import json
from decimal import Decimal
from pathlib import Path
import sys

import modal

OUTPUT = Path("benchmark-results")
OUTPUT.mkdir(exist_ok=True)
phase = sys.argv[1]
bill = modal.Workspace.from_context().billing.summary()
usage = Decimal(bill.metered_cost)
billed = Decimal(bill.billed_cost)
if phase == "before" and (not 0 <= usage <= 29 or billed != 0):
    raise SystemExit("Insufficient verified free credit for a $1 evaluation envelope")
snapshot = {"metered_usd": str(usage), "billed_usd": str(billed)}
(OUTPUT / f"billing-{phase}.json").write_text(json.dumps(snapshot))
print(f"OMNI_BILLING_{phase.upper()}", json.dumps(snapshot), flush=True)
