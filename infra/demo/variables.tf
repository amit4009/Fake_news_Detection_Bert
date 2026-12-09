variable "project" {
  type    = string
  default = "fakenews"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "image" {
  type        = string
  description = "Full image URI in ECR, e.g. <account>.dkr.ecr.us-east-1.amazonaws.com/fakenews-api:v4-abc1234"
}

variable "container_port" {
  type    = number
  default = 8000
}

# 2 vCPU is the deployment target the latency rule was measured on (p95 < 500 ms).
variable "task_cpu" {
  type    = number
  default = 2048
}

# The fp32 1.5B model uses ~7.3 GB; 10 GB leaves headroom. Fargate allows 4-16 GB at 2 vCPU.
variable "task_memory" {
  type    = number
  default = 10240
}

variable "auto_shutdown_hours" {
  type        = number
  default     = 3
  description = "Hours after each apply until the service is scaled to zero and the ALB deleted."
  validation {
    condition     = var.auto_shutdown_hours >= 1 && var.auto_shutdown_hours <= 12
    error_message = "auto_shutdown_hours must be between 1 and 12."
  }
}

variable "allowed_cidrs" {
  type        = list(string)
  default     = ["0.0.0.0/0"]
  description = "Who may call the API. Narrow it to your IP (x.x.x.x/32) for a private demo."
}
