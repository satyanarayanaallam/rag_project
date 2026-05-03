terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
  backend "s3" {
    bucket = "satya-rag-terraform-state"
    key    = "rag-project/terraform.tfstate"
    region = "us-east-1"
  }
}

provider "aws" {
  region = "us-east-1"
}

# ── Variables ──────────────────────────────────────────────────────────────

variable "environment" {
  description = "Deployment environment"
  type        = string
  default     = "dev"
}

variable "db_password" {
  description = "RDS master password"
  type        = string
  sensitive   = true
}

# ── VPC ────────────────────────────────────────────────────────────────────

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "rag-vpc"
  cidr = "10.0.0.0/16"

  azs             = ["us-east-1a", "us-east-1b"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24"]

  enable_nat_gateway = true
  single_nat_gateway = true   # one NAT = lower cost for dev

  tags = { Environment = var.environment }
}

# ── Security groups ────────────────────────────────────────────────────────

# Security group for RDS — only allow traffic from inside the VPC
resource "aws_security_group" "rds" {
  name        = "rag-rds-sg"
  description = "Allow PostgreSQL from within VPC"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port   = 5432
    to_port     = 5432
    protocol    = "tcp"
    cidr_blocks = [module.vpc.vpc_cidr_block]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "rag-rds-sg" }
}

# Security group for ECS tasks
resource "aws_security_group" "ecs_tasks" {
  name        = "rag-ecs-tasks-sg"
  description = "Allow inbound on 8000 and all outbound"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = [module.vpc.vpc_cidr_block]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "rag-ecs-tasks-sg" }
}

# Security group for ALB — allow public HTTP/HTTPS
resource "aws_security_group" "alb" {
  name        = "rag-alb-sg"
  description = "Allow HTTP and HTTPS from internet"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "rag-alb-sg" }
}

# ── RDS subnet group ───────────────────────────────────────────────────────

resource "aws_db_subnet_group" "main" {
  name       = "rag-db-subnet-group"
  subnet_ids = module.vpc.private_subnets

  tags = { Name = "rag-db-subnet-group" }
}

# ── ECR repositories ───────────────────────────────────────────────────────

resource "aws_ecr_repository" "query_service" {
  name                 = "rag-query-service"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = { Environment = var.environment }
}

resource "aws_ecr_repository" "ingestion_service" {
  name                 = "rag-ingestion-service"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = { Environment = var.environment }
}

# ── S3 bucket for documents ────────────────────────────────────────────────

resource "aws_s3_bucket" "documents" {
  bucket = "rag-documents-${var.environment}-${data.aws_caller_identity.current.account_id}"

  tags = { Environment = var.environment }
}

resource "aws_s3_bucket_versioning" "documents" {
  bucket = aws_s3_bucket.documents.id
  versioning_configuration {
    status = "Enabled"
  }
}

# Block all public access to documents bucket
resource "aws_s3_bucket_public_access_block" "documents" {
  bucket                  = aws_s3_bucket.documents.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ── SQS queue for ingestion events ────────────────────────────────────────

resource "aws_sqs_queue" "ingestion" {
  name                       = "rag-ingestion-queue"
  visibility_timeout_seconds = 300
  message_retention_seconds  = 86400

  tags = { Environment = var.environment }
}

# SQS policy — allow S3 to send messages
resource "aws_sqs_queue_policy" "ingestion" {
  queue_url = aws_sqs_queue.ingestion.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "s3.amazonaws.com" }
      Action    = "sqs:SendMessage"
      Resource  = aws_sqs_queue.ingestion.arn
      Condition = {
        ArnLike = {
          "aws:SourceArn" = aws_s3_bucket.documents.arn
        }
      }
    }]
  })
}

# S3 → SQS notification on new file upload
resource "aws_s3_bucket_notification" "doc_upload" {
  bucket = aws_s3_bucket.documents.id

  queue {
    queue_arn = aws_sqs_queue.ingestion.arn
    events    = ["s3:ObjectCreated:*"]
  }

  depends_on = [aws_sqs_queue_policy.ingestion]
}

# ── RDS PostgreSQL with pgvector ───────────────────────────────────────────

resource "aws_db_instance" "pgvector" {
  identifier        = "rag-pgvector-${var.environment}"
  engine            = "postgres"
  engine_version    = "16.1"
  instance_class    = "db.t3.medium"
  allocated_storage = 20
  storage_encrypted = true

  db_name  = "ragdb"
  username = "ragadmin"
  password = var.db_password

  db_subnet_group_name   = aws_db_subnet_group.main.name
  vpc_security_group_ids = [aws_security_group.rds.id]

  backup_retention_period = 7
  skip_final_snapshot     = true   # set to false in production

  tags = { Environment = var.environment }
}

# ── ECS cluster ────────────────────────────────────────────────────────────

resource "aws_ecs_cluster" "main" {
  name = "rag-cluster"

  setting {
    name  = "containerInsights"
    value = "enabled"
  }

  tags = { Environment = var.environment }
}

# ── IAM role for ECS tasks ─────────────────────────────────────────────────

resource "aws_iam_role" "ecs_task_execution" {
  name = "rag-ecs-task-execution-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_task_execution" {
  role       = aws_iam_role.ecs_task_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

# ECS task role — permissions the app itself needs
resource "aws_iam_role" "ecs_task" {
  name = "rag-ecs-task-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
    }]
  })
}

# Allow ECS tasks to call Bedrock, S3, SQS, Secrets Manager
resource "aws_iam_role_policy" "ecs_task_permissions" {
  name = "rag-ecs-task-permissions"
  role = aws_iam_role.ecs_task.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "bedrock:InvokeModel",
          "bedrock:InvokeModelWithResponseStream"
        ]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
        Resource = [
          aws_s3_bucket.documents.arn,
          "${aws_s3_bucket.documents.arn}/*"
        ]
      },
      {
        Effect = "Allow"
        Action = [
          "sqs:ReceiveMessage",
          "sqs:DeleteMessage",
          "sqs:GetQueueAttributes"
        ]
        Resource = aws_sqs_queue.ingestion.arn
      },
      {
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = aws_secretsmanager_secret.rag_secrets.arn
      }
    ]
  })
}

# ── ALB ────────────────────────────────────────────────────────────────────

resource "aws_lb" "main" {
  name               = "rag-alb"
  internal           = false
  load_balancer_type = "application"
  security_groups    = [aws_security_group.alb.id]
  subnets            = module.vpc.public_subnets

  tags = { Environment = var.environment }
}

resource "aws_lb_target_group" "query_service" {
  name        = "rag-query-tg"
  port        = 8000
  protocol    = "HTTP"
  vpc_id      = module.vpc.vpc_id
  target_type = "ip"

  health_check {
    path                = "/health"
    interval            = 30
    timeout             = 5
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "http" {
  load_balancer_arn = aws_lb.main.arn
  port              = 80
  protocol          = "HTTP"

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.query_service.arn
  }
}

# ── Secrets Manager ────────────────────────────────────────────────────────

resource "aws_secretsmanager_secret" "rag_secrets" {
  name                    = "rag-project/${var.environment}/secrets"
  recovery_window_in_days = 0   # immediate deletion for dev; set 7 for prod
}

resource "aws_secretsmanager_secret_version" "rag_secrets" {
  secret_id = aws_secretsmanager_secret.rag_secrets.id
  secret_string = jsonencode({
    db_password = var.db_password
    db_host     = aws_db_instance.pgvector.address
    db_name     = "ragdb"
    db_user     = "ragadmin"
  })

  depends_on = [aws_db_instance.pgvector]
}

# ── CloudWatch log groups ──────────────────────────────────────────────────

resource "aws_cloudwatch_log_group" "query_service" {
  name              = "/ecs/rag-query-service"
  retention_in_days = 30
}

resource "aws_cloudwatch_log_group" "ingestion_worker" {
  name              = "/ecs/rag-ingestion-worker"
  retention_in_days = 30
}

# ── Data sources ───────────────────────────────────────────────────────────

data "aws_caller_identity" "current" {}

# ── Outputs ────────────────────────────────────────────────────────────────

output "alb_dns_name" {
  description = "ALB DNS name — use this to call the API"
  value       = aws_lb.main.dns_name
}

output "ecr_query_url" {
  description = "ECR URL for query service image"
  value       = aws_ecr_repository.query_service.repository_url
}

output "ecr_ingestion_url" {
  description = "ECR URL for ingestion service image"
  value       = aws_ecr_repository.ingestion_service.repository_url
}

output "rds_endpoint" {
  description = "RDS endpoint for pgvector"
  value       = aws_db_instance.pgvector.address
  sensitive   = true
}

output "sqs_queue_url" {
  description = "SQS queue URL for ingestion events"
  value       = aws_sqs_queue.ingestion.url
}

output "documents_bucket" {
  description = "S3 bucket name for documents"
  value       = aws_s3_bucket.documents.bucket
}
