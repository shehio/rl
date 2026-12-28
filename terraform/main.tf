provider "aws" {
  region = var.aws_region
}

resource "aws_vpc" "main" {
  cidr_block = "10.0.0.0/16"
  enable_dns_support = true
  enable_dns_hostnames = true
  tags = {
    Name = "policy-gradient-vpc"
  }
}

resource "aws_internet_gateway" "gw" {
  vpc_id = aws_vpc.main.id
  tags = {
    Name = "policy-gradient-igw"
  }
}

resource "aws_subnet" "main" {
  vpc_id                  = aws_vpc.main.id
  cidr_block              = "10.0.1.0/24"
  map_public_ip_on_launch = true
  availability_zone       = "${var.aws_region}a"
  tags = {
    Name = "policy-gradient-subnet"
  }
}

resource "aws_route_table" "main" {
  vpc_id = aws_vpc.main.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.gw.id
  }
  tags = {
    Name = "policy-gradient-rt"
  }
}

resource "aws_route_table_association" "a" {
  subnet_id      = aws_subnet.main.id
  route_table_id = aws_route_table.main.id
}

resource "aws_security_group" "allow_ssh" {
  name        = "allow_ssh"
  description = "Allow SSH inbound traffic"
  vpc_id      = aws_vpc.main.id
  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.ssh_cidr]
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "gpu_runner" {
  ami           = var.ami_id
  instance_type = var.instance_type
  key_name      = var.key_name
  subnet_id     = aws_subnet.main.id
  vpc_security_group_ids = [aws_security_group.allow_ssh.id]

  # The instance shuts itself down (see user_data). Stopping ends the GPU charge but
  # keeps the disk, so the checkpoints can still be copied. Then run terraform destroy.
  instance_initiated_shutdown_behavior = "stop"

  tags = {
    Name = "pytorch-gpu-runner"
  }

  user_data = <<-EOF
    #!/bin/bash
    set -e
    exec > >(tee /var/log/user-data.log|logger -t user-data -s 2>/dev/console) 2>&1
    echo "Starting user data script..."

    # Stop after this long whatever happens below, so a failed run doesn't keep billing
    shutdown -h +${var.max_hours * 60}

    cd /home/ubuntu
    echo "Current directory: $(pwd)"

    # Clone using HTTPS instead of SSH
    echo "Cloning repository..."
    git clone https://github.com/shehio/rl.git || true
    cd rl
    echo "Repository cloned to: $(pwd)"

    # Make setup script executable and run it
    echo "Making setup script executable..."
    chmod +x terraform/setup.sh
    echo "Running setup script..."
    bash terraform/setup.sh

    echo "User data script completed successfully!"
  EOF
}
