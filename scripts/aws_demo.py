"""Run the on-demand AWS demo: push the image, bring the stack up, check it, tear it down.

    uv run poe aws-demo push      # build, tag as v<model>-<git sha>, push to ECR
    uv run poe aws-demo up        # terraform apply (asks to confirm), then the smoke test
    uv run poe aws-demo up --tag v3-ac0710b   # deploy an older image (rollback)
    uv run poe aws-demo status    # URL, running tasks, auto-shutdown time
    uv run poe aws-demo down      # terraform destroy (asks to confirm)

One-time setup first (see infra/README.md): `terraform apply` in infra/bootstrap.
Needs the AWS CLI (logged in), Terraform >= 1.10 and Docker.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = ROOT / "infra" / "bootstrap"
DEMO = ROOT / "infra" / "demo"
LOCAL_IMAGE = "fakenews-api:dev"
# The model baked into the image, passed to `docker build` so the tag and the weights agree.
# v3 (0.5B): v4 (1.5B) took ~1.3 s per headline on Fargate, see docs/decisions/003.
MODEL_DIR_REL = "outputs/merged/v3"
MODEL_DIR = ROOT / MODEL_DIR_REL


def run(cmd: list[str], *, capture: bool = False, stdin: str | None = None) -> str:
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(
        cmd, check=True, text=True, capture_output=capture, input=stdin, cwd=ROOT
    )
    return result.stdout.strip() if capture else ""


def tf_output(stack: Path, name: str) -> str:
    return run(["terraform", f"-chdir={stack}", "output", "-raw", name], capture=True)


def bootstrap() -> tuple[str, str, str]:
    """Region, ECR repository URL and state bucket from the bootstrap stack."""
    try:
        return (
            tf_output(BOOTSTRAP, "region"),
            tf_output(BOOTSTRAP, "ecr_repository_url"),
            tf_output(BOOTSTRAP, "tfstate_bucket"),
        )
    except subprocess.CalledProcessError:
        sys.exit("Bootstrap stack not applied yet; see infra/README.md (one-time setup).")


def image_tag() -> str:
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    sha = run(["git", "rev-parse", "--short", "HEAD"], capture=True)
    return f"v{meta['model_version']}-{sha}"


def latest_image(region: str, repo_url: str) -> str:
    repo = repo_url.split("/", 1)[1]
    tag = run(
        [
            "aws", "ecr", "describe-images", "--region", region, "--repository-name", repo,
            # tagged images only: untagged entries (e.g. older pushes' child manifests) have no tag
            "--query", "sort_by(imageDetails[?imageTags],&imagePushedAt)[-1].imageTags[0]",
            "--output", "text",
        ],
        capture=True,
    )  # fmt: skip
    if tag in ("", "None"):
        sys.exit("No image in ECR yet: run `uv run poe aws-demo push` first.")
    return f"{repo_url}:{tag}"


def push(region: str, repo_url: str) -> None:
    tag = image_tag()
    repo = repo_url.split("/", 1)[1]
    exists = subprocess.run(
        [
            "aws", "ecr", "describe-images", "--region", region, "--repository-name", repo,
            "--image-ids", f"imageTag={tag}",
        ],
        capture_output=True, cwd=ROOT,
    ).returncode == 0  # fmt: skip
    if exists:
        print(f"{repo_url}:{tag} already in ECR (tags are immutable); nothing to push.")
        return
    if run(["git", "status", "--porcelain", "--untracked-files=no"], capture=True):
        sys.exit("Uncommitted changes: commit first so the image tag names the code inside it.")
    # No provenance attestation: it would add 2 untagged ECR entries per push, and the
    # lifecycle rule ("keep 2 images") counts entries, so it would no longer keep a rollback.
    # Cached layers: quick if nothing changed.
    run(
        ["docker", "build", "--provenance=false", "--build-arg", "MODEL_FROM=local",
         "--build-arg", f"MODEL_DIR={MODEL_DIR_REL}", "-t", LOCAL_IMAGE, "."]
    )  # fmt: skip
    password = run(["aws", "ecr", "get-login-password", "--region", region], capture=True)
    registry = repo_url.split("/", 1)[0]
    run(["docker", "login", "--username", "AWS", "--password-stdin", registry], stdin=password)
    run(["docker", "tag", LOCAL_IMAGE, f"{repo_url}:{tag}"])
    run(["docker", "push", f"{repo_url}:{tag}"])
    print(f"pushed {repo_url}:{tag}")


def init_demo(region: str, bucket: str) -> None:
    run(
        [
            "terraform", f"-chdir={DEMO}", "init", "-input=false", "-reconfigure",
            f"-backend-config=bucket={bucket}", f"-backend-config=region={region}",
        ]
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=["push", "up", "status", "down"])
    parser.add_argument("--yes", action="store_true", help="skip Terraform's confirmation prompt")
    parser.add_argument("--hours", type=int, default=3, help="auto-shutdown after this many hours")
    parser.add_argument(
        "--tag", help="up: deploy this image tag instead of the newest (rollback, e.g. v3-8506cf9)"
    )
    args = parser.parse_args()
    region, repo_url, bucket = bootstrap()
    approve = ["-auto-approve"] if args.yes else []

    if args.command == "push":
        push(region, repo_url)
        return

    init_demo(region, bucket)
    if args.command == "up":
        image = f"{repo_url}:{args.tag}" if args.tag else latest_image(region, repo_url)
        run(
            ["terraform", f"-chdir={DEMO}", "apply", f"-var=image={image}",
             f"-var=region={region}", f"-var=auto_shutdown_hours={args.hours}", *approve]
        )  # fmt: skip
        url = tf_output(DEMO, "url")
        run([sys.executable, "scripts/smoke_api.py", "--url", url, "--wait", "600"])
        print(f"\nDemo is up: {tf_output(DEMO, 'docs_url')}")
        print(f"Auto-shutdown at {tf_output(DEMO, 'auto_shutdown_at_utc')} UTC. ~$0.17/hour.")
        print("Tear down when done: uv run poe aws-demo down")
    elif args.command == "status":
        try:
            url = tf_output(DEMO, "url")
        except subprocess.CalledProcessError:
            url = ""
        if not url:  # never applied (error) or destroyed (empty outputs)
            print("Demo stack is down (nothing billed per hour).")
            return
        svc = run(
            [
                "aws", "ecs", "describe-services", "--region", region,
                "--cluster", tf_output(DEMO, "cluster"), "--services", tf_output(DEMO, "service"),
                "--query", "services[0].[desiredCount,runningCount]", "--output", "text",
            ],
            capture=True,
        )  # fmt: skip
        print(f"URL: {url}\nTasks desired/running: {svc}")
        if svc.split()[0] == "0":
            print("The auto-shutdown has fired. `up` brings it back; `down` removes the rest.")
        print(f"Auto-shutdown at {tf_output(DEMO, 'auto_shutdown_at_utc')} UTC")
    else:  # down
        run(
            ["terraform", f"-chdir={DEMO}", "destroy", "-var=image=unused",
             f"-var=region={region}", *approve]
        )  # fmt: skip


if __name__ == "__main__":
    main()
