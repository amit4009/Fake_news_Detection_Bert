output "url" {
  value = "http://${aws_lb.api.dns_name}"
}

output "docs_url" {
  value = "http://${aws_lb.api.dns_name}/docs"
}

output "auto_shutdown_at_utc" {
  value = local.shutdown_at
}

output "cluster" {
  value = aws_ecs_cluster.main.name
}

output "service" {
  value = aws_ecs_service.api.name
}

output "log_group" {
  value = aws_cloudwatch_log_group.api.name
}
