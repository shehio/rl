#!/bin/bash
## Assuming you have a key pair called generic in the current region and generic.pem in terraform/
set -e
cd "$(dirname "$0")/../terraform"
terraform init
terraform apply
ssh -i generic.pem "ubuntu@$(terraform output -raw public_ip)"
