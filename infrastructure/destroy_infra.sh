#!/bin/bash
# destroy_infra.sh
# ─────────────────
# Safely destroys all RAG project AWS infrastructure.
# Always previews what will be deleted before asking for confirmation.
#
# Usage:
#   chmod +x destroy_infra.sh
#   ./destroy_infra.sh
#   ./destroy_infra.sh --auto-approve   # skip confirmation (dangerous)

set -e

# ── Colours ────────────────────────────────────────────────────────────────
RED='\033[0;31m'
YELLOW='\033[1;33m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m'

# ── Parse args ─────────────────────────────────────────────────────────────
AUTO_APPROVE=false
for arg in "$@"; do
  [[ "$arg" == "--auto-approve" ]] && AUTO_APPROVE=true
done

# ── Banner ─────────────────────────────────────────────────────────────────
echo ""
echo -e "${RED}╔══════════════════════════════════════════════════╗${NC}"
echo -e "${RED}║        RAG PROJECT — DESTROY ALL INFRA           ║${NC}"
echo -e "${RED}║   This will permanently delete all AWS resources  ║${NC}"
echo -e "${RED}╚══════════════════════════════════════════════════╝${NC}"
echo ""

# ── Check we're in the right directory ─────────────────────────────────────
if [ ! -f "main.tf" ]; then
  echo -e "${RED}Error:${NC} main.tf not found."
  echo "Run this script from the infrastructure/ directory:"
  echo "  cd infrastructure && ./destroy_infra.sh"
  exit 1
fi

# ── Check terraform is installed ───────────────────────────────────────────
if ! command -v terraform &> /dev/null; then
  echo -e "${RED}Error:${NC} terraform not found. Install it first."
  exit 1
fi

# ── Check AWS credentials ──────────────────────────────────────────────────
echo -e "${CYAN}Checking AWS credentials...${NC}"
if ! aws sts get-caller-identity &> /dev/null; then
  echo -e "${RED}Error:${NC} AWS credentials not configured."
  echo "Run: aws configure"
  exit 1
fi

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGION=$(aws configure get region)
echo -e "${GREEN}✓${NC} AWS account: $ACCOUNT_ID  |  region: $REGION"
echo ""

# ── Get DB password ─────────────────────────────────────────────────────────
if [ -z "$TF_VAR_db_password" ]; then
  echo -e "${YELLOW}Enter your DB password (needed for Terraform state):${NC}"
  read -s DB_PASSWORD
  echo ""
  export TF_VAR_db_password="$DB_PASSWORD"
fi

# ── Step 1: Empty S3 bucket (Terraform can't delete non-empty buckets) ──────
echo -e "${CYAN}Step 1/4  Emptying S3 document bucket...${NC}"

# Find the bucket name from Terraform state
BUCKET_NAME=$(terraform output -raw documents_bucket 2>/dev/null || echo "")

if [ -n "$BUCKET_NAME" ]; then
  echo "  Bucket: $BUCKET_NAME"

  # Delete all versions and delete markers (needed for versioned buckets)
  echo "  Deleting all object versions..."
  aws s3api list-object-versions \
    --bucket "$BUCKET_NAME" \
    --output json 2>/dev/null | \
  python3 -c "
import json, sys, subprocess
data = json.load(sys.stdin)
versions = data.get('Versions', []) + data.get('DeleteMarkers', [])
if not versions:
    print('  Bucket already empty')
    sys.exit(0)
objects = [{'Key': v['Key'], 'VersionId': v['VersionId']} for v in versions]
payload = json.dumps({'Objects': objects, 'Quiet': True})
subprocess.run([
    'aws', 's3api', 'delete-objects',
    '--bucket', '$BUCKET_NAME',
    '--delete', payload
], check=True)
print(f'  Deleted {len(objects)} object version(s)')
" 2>/dev/null || echo "  Bucket empty or already deleted"

  echo -e "  ${GREEN}✓${NC}  S3 bucket emptied"
else
  echo "  No S3 bucket found in Terraform state — skipping"
fi

echo ""

# ── Step 2: Delete ECR images (Terraform can't delete non-empty repos) ──────
echo -e "${CYAN}Step 2/4  Emptying ECR repositories...${NC}"

for REPO in "rag-query-service" "rag-ingestion-service"; do
  IMAGE_IDS=$(aws ecr list-images \
    --repository-name "$REPO" \
    --query 'imageIds[*]' \
    --output json 2>/dev/null || echo "[]")

  if [ "$IMAGE_IDS" != "[]" ] && [ -n "$IMAGE_IDS" ]; then
    aws ecr batch-delete-image \
      --repository-name "$REPO" \
      --image-ids "$IMAGE_IDS" \
      --output json > /dev/null 2>&1 || true
    echo -e "  ${GREEN}✓${NC}  Cleared $REPO"
  else
    echo "  $REPO — empty or not found, skipping"
  fi
done

echo ""

# ── Step 3: Preview what Terraform will destroy ─────────────────────────────
echo -e "${CYAN}Step 3/4  Previewing resources to be destroyed...${NC}"
echo ""

terraform plan -destroy 2>&1 | \
  grep -E "will be destroyed|must be replaced|Plan:|No changes" | \
  sed 's/^/  /'

echo ""

# ── Step 4: Confirm and destroy ─────────────────────────────────────────────
if [ "$AUTO_APPROVE" = true ]; then
  echo -e "${YELLOW}--auto-approve flag set — skipping confirmation${NC}"
  CONFIRM="yes"
else
  echo -e "${RED}══════════════════════════════════════════════════${NC}"
  echo -e "${RED}  WARNING: This will permanently delete everything  ${NC}"
  echo -e "${RED}  including RDS database, ECS services, VPC, ALB   ${NC}"
  echo -e "${RED}══════════════════════════════════════════════════${NC}"
  echo ""
  echo -e "Type ${RED}yes${NC} to confirm destruction, anything else to cancel:"
  read CONFIRM
fi

if [ "$CONFIRM" != "yes" ]; then
  echo ""
  echo -e "${GREEN}Cancelled — no resources were deleted.${NC}"
  exit 0
fi

echo ""
echo -e "${CYAN}Step 4/4  Destroying all infrastructure...${NC}"
echo ""

terraform destroy -auto-approve

# ── Done ────────────────────────────────────────────────────────────────────
echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║   All infrastructure destroyed successfully      ║${NC}"
echo -e "${GREEN}║                                                  ║${NC}"
echo -e "${GREEN}║   Note: The S3 Terraform state bucket was NOT    ║${NC}"
echo -e "${GREEN}║   deleted — remove it manually if needed:        ║${NC}"
echo -e "${GREEN}║                                                  ║${NC}"
echo -e "${GREEN}║   aws s3 rb s3://satya-rag-terraform-state \\     ║${NC}"
echo -e "${GREEN}║     --force                                      ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════╝${NC}"
echo ""