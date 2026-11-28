"""Read-only preflight for a single bounded diagnostic, under the workspace spending cap."""
from decimal import Decimal
import modal


def main():
    summary = modal.Workspace.from_context().billing.summary()
    used = summary.metered_cost
    billed = summary.billed_cost
    print(f"Current cycle: metered USD {used}, billed USD {billed}")
    # $3 of headroom covers even a 35-minute L40S diagnostic plus CPU and RAM.
    if not Decimal(0) <= used <= Decimal(27) or billed != 0:
        raise SystemExit("Insufficient verified free allowance for a diagnostic.")


if __name__ == "__main__":
    main()
