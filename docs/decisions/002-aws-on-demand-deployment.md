# 002: Deploy to AWS on demand, with a $5/month ceiling

- **Status:** accepted (2026-12-09)
- **Decision:** run the serving image on **ECS Fargate (2 vCPU / 10 GB) behind an Application Load Balancer**, defined in Terraform (`infra/`), and **create it only for demos**. A permanent bootstrap stack holds the image registry, Terraform state and a **$5/month budget alarm**. Every demo stack schedules its own shutdown after 3 hours.

## Context

- The served model (merged v4, fp32 on CPU, decision 001) needs about 7.3 GB of RAM and 2 vCPUs to meet the p95 < 500 ms rule. Measured in Docker with `--cpus 2 --memory 16g`: p95 389 ms.
- The goal is a production-style deployment to show in interviews, not a service with users. Budget: at most $4-5 per month.
- Approximate us-east-1 on-demand prices (third-party summaries of AWS pricing, Dec 2026): Fargate $0.04048 per vCPU-hour and $0.004445 per GB-hour; ALB about $0.0225/hour plus usage; public IPv4 $0.005/hour each.

## Options

| Option | Cost | Notes |
| --- | ---: | --- |
| Fargate + ALB, always on | about $115-140/month | 25-30x the budget |
| **Fargate + ALB, on demand** | **about $0.17/hour while up; about $0.40/month otherwise** | same architecture; 5-8 min to start |
| EC2 instance, always on | about $75-95/month for 2 vCPU / 16 GB | servers to patch; still over budget |
| App Runner | — | closed to new customers in 2026 |
| Smaller model (v3, 3.1 GB) always on | about $70+/month | -0.6 F1 and still over budget |

## Decision and reasons

1. **Same architecture as a permanent deployment; only its lifetime differs.** Registry, load balancer, health checks, circuit-breaker rollback, logs and IAM are all real. That makes it the right thing to show and explain.
2. **Spending is capped by design, not only by an alert.** AWS budgets cannot stop spending and billing data lags, so the demo stack schedules its own shutdown (scale to zero + delete the ALB) 3 hours after every apply. A forgotten demo costs at most about $0.50.
3. **No NAT gateway.** It would cost more per month (about $33) than the entire demo budget. Tasks get public IPs in public subnets, and their security group admits only the load balancer.
4. **Model baked into the image.** One immutable tag (`v4-<git sha>`) is one code + model pair, the task starts without network calls to a model store, and rollback is redeploying the previous tag. Cost: a 4 GB image (about $0.30/month in ECR) and slower cold starts.

## Consequences

- No permanent URL and no HTTPS (that needs a domain). Start the stack about 10 minutes before a demo.
- Phase 8 drift monitoring cannot rely on continuous production traffic. It will replay held-out and out-of-domain data through the API to produce request logs.
- The path to permanent production is written down in `infra/README.md` (HTTPS, 2+ tasks with autoscaling, private subnets with VPC endpoints, OIDC deploy pipeline, alarms). Each item is a change to `infra/demo`, not a redesign.
