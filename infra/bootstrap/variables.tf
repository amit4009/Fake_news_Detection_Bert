variable "project" {
  type    = string
  default = "fakenews"
}

variable "region" {
  type    = string
  default = "us-east-1" # cheapest Fargate rates
}

variable "monthly_budget_usd" {
  type        = number
  default     = 5
  description = "Monthly budget; alerts at 50% and 80% of actual spend and 100% forecast."
}

variable "alert_email" {
  type        = string
  description = "Where budget alerts go. Set it in terraform.tfvars (git-ignored), not in code."
  validation {
    condition     = can(regex("^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$", var.alert_email))
    error_message = "alert_email must be an email address."
  }
}
