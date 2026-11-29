"""Refresh the studio's usage snapshot with the existing deployment credentials."""
import modal

from common.budget import update_snapshot


def main():
    records = modal.Dict.from_name("qwen-image-edit-rapid-studio-jobs-v1", create_if_missing=True)
    workspace = modal.Workspace.from_context()
    snapshot = update_snapshot(records, workspace.billing.summary)
    print(f'Modal budget refreshed for {snapshot["cycle"]}')


if __name__ == "__main__":
    main()
