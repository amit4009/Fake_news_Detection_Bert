# Long-lived resources, created once and kept between demos (~$0.40/month):
#   * ECR repository for the serving image (keeps the last 2 images)
#   * S3 bucket for the demo stack's Terraform state
#   * Monthly cost budget with email alerts
#
#   cd infra/bootstrap && terraform init && terraform apply -var alert_email=you@example.com
#
# State for this stack is local (terraform.tfstate here, git-ignored): it creates the bucket
# that would otherwise hold it.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = var.project, stack = "bootstrap", managed_by = "terraform" }
  }
}

data "aws_caller_identity" "current" {}

# ---------------------------------------------------------------- image registry
resource "aws_ecr_repository" "api" {
  name                 = "${var.project}-api"
  image_tag_mutability = "IMMUTABLE" # a tag always means the same code + model
  force_delete         = true        # allow `terraform destroy` even with images inside

  image_scanning_configuration {
    scan_on_push = true # free basic vulnerability scan
  }
}

resource "aws_ecr_lifecycle_policy" "api" {
  repository = aws_ecr_repository.api.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 2 most recent images (current + rollback); ~$0.10/GB-month each"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 2 }
      action       = { type = "expire" }
    }]
  })
}

# ---------------------------------------------------------------- remote state for the demo stack
resource "aws_s3_bucket" "tfstate" {
  bucket        = "${var.project}-tfstate-${data.aws_caller_identity.current.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_versioning" "tfstate" {
  bucket = aws_s3_bucket.tfstate.id
  versioning_configuration {
    status = "Enabled" # recover from a corrupted state file
  }
}

resource "aws_s3_bucket_public_access_block" "tfstate" {
  bucket                  = aws_s3_bucket.tfstate.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---------------------------------------------------------------- cost guardrail
# AWS has no hard spending cap; a budget *alerts*. The demo stack's self-destruct timer
# (infra/demo, auto_shutdown_hours) is what actually stops the spending.
resource "aws_budgets_budget" "monthly" {
  name         = "${var.project}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_types {
    # Count usage even when free-tier credits pay for it, so the alarm reflects what the demo
    # really costs rather than staying at $0 until the credits run out.
    include_credit = false
    include_refund = false
  }

  # Early warning, actual spend
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 50
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }

  # Current pace will exceed the limit this month
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.alert_email]
  }
}
