# Replace 'yourname' with something unique — S3 bucket names are global
aws s3 mb s3://satya-rag-terraform-state --region us-east-1

aws s3api put-bucket-versioning \
  --bucket satya-rag-terraform-state \
  --versioning-configuration Status=Enabled

  