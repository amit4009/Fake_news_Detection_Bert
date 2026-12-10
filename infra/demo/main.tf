# The on-demand demo environment: create it before a demo, destroy it after.
#
#   uv run poe aws-demo up      # terraform apply; returns when the API is healthy (~5-8 min)
#   uv run poe aws-demo down    # terraform destroy
#
# Cost while it exists: ~$0.17/hour (Fargate 2 vCPU / 10 GB + load balancer + public IPs).
# Safety net: auto_shutdown_hours after every apply, EventBridge Scheduler scales the service to
# zero and deletes the load balancer, which stops all hourly charges. The next apply recreates
# them. What remains (VPC, subnets, security groups, cluster, logs) costs nothing.
#
# No NAT gateway (~$33/month even idle): tasks run in public subnets with a public IP, and
# their security group accepts traffic only from the load balancer.

terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
  # bucket and region are passed at init time (scripts/aws_demo.py reads them from bootstrap)
  backend "s3" {
    key          = "demo/terraform.tfstate"
    use_lockfile = true # S3-native state locking, no DynamoDB table needed
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = var.project, stack = "demo", managed_by = "terraform" }
  }
}

locals {
  name = "${var.project}-demo"
}

data "aws_availability_zones" "available" {
  state = "available"
}

# ---------------------------------------------------------------- network
resource "aws_vpc" "main" {
  cidr_block           = "10.20.0.0/16"
  enable_dns_hostnames = true
  tags                 = { Name = local.name }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
}

# An application load balancer needs subnets in two availability zones.
resource "aws_subnet" "public" {
  count                   = 2
  vpc_id                  = aws_vpc.main.id
  cidr_block              = cidrsubnet(aws_vpc.main.cidr_block, 8, count.index)
  availability_zone       = data.aws_availability_zones.available.names[count.index]
  map_public_ip_on_launch = false
  tags                    = { Name = "${local.name}-public-${count.index}" }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }
}

resource "aws_route_table_association" "public" {
  count          = 2
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

resource "aws_security_group" "alb" {
  name        = "${local.name}-alb"
  description = "HTTP from allowed clients"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "HTTP"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = var.allowed_cidrs
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_security_group" "task" {
  name        = "${local.name}-task"
  description = "API port from the load balancer only"
  vpc_id      = aws_vpc.main.id

  ingress {
    description     = "API from ALB"
    from_port       = var.container_port
    to_port         = var.container_port
    protocol        = "tcp"
    security_groups = [aws_security_group.alb.id]
  }
  egress {
    description = "Image pull from ECR, logs to CloudWatch"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ---------------------------------------------------------------- load balancer
resource "aws_lb" "api" {
  name               = local.name
  load_balancer_type = "application"
  subnets            = aws_subnet.public[*].id
  security_groups    = [aws_security_group.alb.id]
  idle_timeout       = 60
}

resource "aws_lb_target_group" "api" {
  name                 = local.name
  port                 = var.container_port
  protocol             = "HTTP"
  target_type          = "ip" # required for Fargate (awsvpc networking)
  vpc_id               = aws_vpc.main.id
  deregistration_delay = 15 # finish in-flight requests, but don't slow down destroy

  health_check {
    path                = "/health"
    matcher             = "200"
    interval            = 15
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.api.arn
  port              = 80
  protocol          = "HTTP"
  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api.arn
  }
}

# ---------------------------------------------------------------- container service
resource "aws_ecs_cluster" "main" {
  name = local.name
  setting {
    name  = "containerInsights"
    value = "disabled" # extra metrics cost money; request logs cover the demo
  }
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${local.name}"
  retention_in_days = 7
}

data "aws_iam_policy_document" "ecs_tasks_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

# Lets ECS pull the image and write logs. The app itself calls no AWS APIs, so no task role.
resource "aws_iam_role" "execution" {
  name               = "${local.name}-execution"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_assume.json
}

resource "aws_iam_role_policy_attachment" "execution" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_ecs_task_definition" "api" {
  family                   = local.name
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name         = "api"
    image        = var.image
    essential    = true
    portMappings = [{ containerPort = var.container_port, protocol = "tcp" }]
    environment = [
      { name = "PORT", value = tostring(var.container_port) },
      { name = "FAKENEWS_TORCH_THREADS", value = tostring(var.task_cpu / 1024) },
    ]
    stopTimeout = 30
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.api.name
        awslogs-region        = var.region
        awslogs-stream-prefix = "api"
      }
    }
  }])
}

resource "aws_ecs_service" "api" {
  name            = local.name
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = 1
  launch_type     = "FARGATE"

  # Pulling a 4 GB image and loading the model takes a few minutes; don't let ALB health checks
  # kill the task while it starts.
  health_check_grace_period_seconds = 300

  # A deployment whose tasks never become healthy is stopped and rolled back automatically.
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = aws_subnet.public[*].id
    security_groups  = [aws_security_group.task.id]
    assign_public_ip = true # reach ECR without a NAT gateway
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = var.container_port
  }

  # `terraform apply` returns only once the task is running and healthy.
  wait_for_steady_state = true

  depends_on = [aws_lb_listener.http, aws_iam_role_policy_attachment.execution]
}

# ---------------------------------------------------------------- self-destruct timer
# Every apply (re)sets a one-off schedule auto_shutdown_hours ahead. When it fires it scales the
# service to zero and deletes the load balancer: all hourly charges stop even if you forget
# `down`. EventBridge Scheduler is free at this volume.
locals {
  shutdown_at = formatdate("YYYY-MM-DD'T'hh:mm:ss", timeadd(plantimestamp(), "${var.auto_shutdown_hours}h"))
}

data "aws_iam_policy_document" "scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "shutdown" {
  name               = "${local.name}-shutdown"
  assume_role_policy = data.aws_iam_policy_document.scheduler_assume.json
}

data "aws_iam_policy_document" "shutdown" {
  statement {
    actions   = ["ecs:UpdateService"]
    resources = [aws_ecs_service.api.id]
  }
  statement {
    actions   = ["elasticloadbalancing:DeleteLoadBalancer"]
    resources = [aws_lb.api.arn]
  }
}

resource "aws_iam_role_policy" "shutdown" {
  role   = aws_iam_role.shutdown.id
  policy = data.aws_iam_policy_document.shutdown.json
}

resource "aws_scheduler_schedule" "scale_to_zero" {
  name                         = "${local.name}-scale-to-zero"
  schedule_expression          = "at(${local.shutdown_at})"
  schedule_expression_timezone = "UTC"
  flexible_time_window {
    mode = "OFF"
  }
  target {
    arn      = "arn:aws:scheduler:::aws-sdk:ecs:updateService"
    role_arn = aws_iam_role.shutdown.arn
    input = jsonencode({
      Cluster      = aws_ecs_cluster.main.name
      Service      = aws_ecs_service.api.name
      DesiredCount = 0
    })
  }
}

resource "aws_scheduler_schedule" "delete_load_balancer" {
  name                         = "${local.name}-delete-alb"
  schedule_expression          = "at(${local.shutdown_at})"
  schedule_expression_timezone = "UTC"
  flexible_time_window {
    mode = "OFF"
  }
  target {
    arn      = "arn:aws:scheduler:::aws-sdk:elasticloadbalancingv2:deleteLoadBalancer"
    role_arn = aws_iam_role.shutdown.arn
    input    = jsonencode({ LoadBalancerArn = aws_lb.api.arn })
  }
}
