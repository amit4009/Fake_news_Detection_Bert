# On-demand AWS demo

The serving image (see the root `Dockerfile`) runs on **ECS Fargate behind an Application Load Balancer**. The environment exists only while a demo is running: create it before, destroy it after. Everything is Terraform; nothing is clicked together in the console.

```text
   client ──HTTP──▶ ALB (2 AZs, /health checks) ──▶ Fargate task: 2 vCPU / 10 GB
                                                      fakenews-api:v4-<git sha> from ECR
                                                      logs ─▶ CloudWatch (7 days)
   EventBridge Scheduler (apply + 3 h) ──▶ scale service to 0 + delete ALB
```

| Stack | Lifetime | Contents | Cost |
| --- | --- | --- | --- |
| `bootstrap/` | permanent | ECR repository (last 2 images), S3 bucket for demo state, **$5/month budget alarm** | about $0.40/month |
| `demo/` | per demo | VPC + 2 public subnets, ALB, ECS cluster/service/task, log group, IAM roles, self-destruct schedules | about **$0.17/hour** while up |

A 2-hour demo costs about $0.35. Ten of them in a month, plus image storage, is about $4.

## Cost guardrails

1. **Budget alarm** (`bootstrap/`): $5/month, emails at 50% and 80% of actual spend and when the forecast exceeds 100%. Credits are *not* subtracted, so it tracks real usage. AWS budgets alert; they cannot stop spending, and billing data lags by up to a day.
2. **Self-destruct timer** (`demo/`): every `apply` schedules, 3 hours later (`--hours` to change, max 12), a scale-to-zero of the service and deletion of the load balancer. That stops every hourly charge if you forget `down`. Worst case for a forgotten demo: about $0.50.
3. **No NAT gateway** (about $33/month even when idle): tasks run in public subnets with a public IP; their security group only admits traffic from the load balancer.
4. **No Container Insights**, 7-day log retention, ECR keeps only 2 images.

## One-time setup

1. **AWS account.** Use an IAM user or IAM Identity Center user with admin rights for setup, not the root user. Turn on MFA for root.
2. **Install tools:** [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) and Terraform 1.10 or newer (`winget install Hashicorp.Terraform` on Windows). Then sign in: `aws configure` (access key) or `aws configure sso`, and check with `aws sts get-caller-identity`.
3. **Bootstrap** (creates the registry, state bucket and budget):

   ```bash
   cd infra/bootstrap
   echo 'alert_email = "you@example.com"' > terraform.tfvars   # git-ignored
   terraform init
   terraform apply
   ```

4. **Build and push the image** (needs `outputs/merged/v3` from `uv run poe merge`, and a clean git tree so the tag names the exact code):

   ```bash
   uv run poe aws-demo push      # ~3 GB upload the first time; later pushes reuse layers
   ```

## Each demo

```bash
uv run poe aws-demo up        # terraform apply → waits for a healthy task → runs the smoke test
                              # about 5-8 min; prints the /docs URL and the shutdown time
uv run poe aws-demo status    # URL, desired/running tasks, auto-shutdown time
uv run poe aws-demo down      # terraform destroy: back to $0/hour
```

Start it 10 minutes before the interview. Logs: CloudWatch log group `/ecs/fakenews-demo`, or `aws logs tail /ecs/fakenews-demo --follow`.

To restrict who can call the API, pass your IP: `terraform -chdir=infra/demo apply -var 'allowed_cidrs=["203.0.113.7/32"]' ...`.

## What a permanent production setup would add

These are deliberately left out to keep the demo cheap, and each is a small change to `demo/`:

- **HTTPS**: a domain in Route 53 (about $0.50/month plus the domain) and an ACM certificate on a 443 listener, redirecting 80 to 443.
- **High availability**: `desired_count = 2` across both AZs, plus target-tracking autoscaling on CPU or request count (doubles the hourly cost).
- **Private subnets with VPC endpoints** for ECR, S3 and CloudWatch instead of public IPs on tasks.
- **Deploy pipeline**: GitHub Actions with OIDC (no stored AWS keys). It can't build this image today because the model isn't in git; it would pull the weights from S3 or the MLflow registry during the build.
- **Alarms**: CloudWatch alarms on 5xx rate, p95 latency and unhealthy host count.
