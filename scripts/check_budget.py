"""Read-only preflight for a single bounded diagnostic, under the workspace spending cap."""
from decimal import Decimal
import modal


def main():
    summary = modal.Workspace.from_context().billing.summary()
    used = summary.metered_cost
    billed = summary.billed_cost
    print(f"Current cycle: metered USD {used}, billed USD {billed}")
    # Preserve at least $3 of free allowance for personal use. This is a
    # preflight, not a hard per-run or monthly spending enforcement mechanism.
    if not Decimal(0) <= used <= Decimal(27) or billed != 0:
        raise SystemExit("Insufficient verified free allowance for a diagnostic.")


if __name__ == "__main__":
    main()
