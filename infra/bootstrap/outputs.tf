output "region" {
  value = var.region
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "tfstate_bucket" {
  value = aws_s3_bucket.tfstate.bucket
}
