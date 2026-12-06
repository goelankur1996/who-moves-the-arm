#!/usr/bin/env bash
# Launch the best GPU instance AWS will give us for the retrain. Tries instance types from best to
# acceptable, each in every region and every default subnet (availability zone), and repeats the
# round every minute until one starts. Run it from the repo on the Mac:
#     bash scripts/launch_gpu.sh                       # us-east-1 first, then ap-south-1
#     REGIONS="ap-south-1" bash scripts/launch_gpu.sh  # one region only
# Creates, once per region, a key pair (~/.ssh/wmta-<region>.pem) and a security group "wmta-train"
# that allows SSH from this Mac's current IP only. The instance stops (not terminates) on shutdown.
# Written for macOS's bash 3.2 (no associative arrays).
set -u
# 4-GPU machines first (B, C and C-ACT each on its own GPU), then 1-GPU machines with many CPUs.
TYPES="g6e.12xlarge g5.12xlarge g6.12xlarge g5.8xlarge g6.8xlarge g6e.4xlarge g5.4xlarge g6.4xlarge"
REGION_LIST=(${REGIONS:-us-east-1 ap-south-1})
DISK_GB=${DISK_GB:-400}
NAME=wmta-train
vcpu() { case "$1" in *.12xlarge) echo 48 ;; *.8xlarge) echo 32 ;; *.4xlarge) echo 16 ;; *) echo 8 ;; esac; }

MYIP=$(curl -s https://checkip.amazonaws.com)
echo "this Mac's IP: $MYIP"
AMI=(); SG=(); SUBNETS=(); QUOTA=()
for i in "${!REGION_LIST[@]}"; do
  r=${REGION_LIST[$i]}
  # The newest "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)" from Amazon (looked up with
  # describe-images: this AWS user may not read the public SSM parameter for it).
  AMI[$i]=$(aws ec2 describe-images --region "$r" --owners amazon \
            --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" Name=state,Values=available \
            --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  if [[ "${AMI[$i]}" != ami-* ]]; then echo "$r: no Deep Learning AMI found (got '${AMI[$i]}'); stop"; exit 1; fi
  if ! aws ec2 describe-key-pairs --key-names "wmta-$r" --region "$r" >/dev/null 2>&1; then
    aws ec2 create-key-pair --key-name "wmta-$r" --region "$r" --query KeyMaterial --output text > ~/.ssh/"wmta-$r".pem
    chmod 600 ~/.ssh/"wmta-$r".pem
    echo "$r: created key pair wmta-$r (~/.ssh/wmta-$r.pem)"
  fi
  vpc=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --region "$r" --query 'Vpcs[0].VpcId' --output text)
  sg=$(aws ec2 describe-security-groups --filters Name=group-name,Values=$NAME Name=vpc-id,Values="$vpc" --region "$r" \
       --query 'SecurityGroups[0].GroupId' --output text)
  if [ "$sg" = "None" ]; then
    sg=$(aws ec2 create-security-group --group-name $NAME --description "who-moves-the-arm training" --vpc-id "$vpc" \
         --region "$r" --query GroupId --output text)
  fi
  aws ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$MYIP/32" --region "$r" >/dev/null 2>&1 || true
  SG[$i]=$sg
  SUBNETS[$i]=$(aws ec2 describe-subnets --filters Name=vpc-id,Values="$vpc" Name=default-for-az,Values=true --region "$r" \
                --query 'Subnets[*].SubnetId' --output text)
  QUOTA[$i]=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --region "$r" \
              --query Quota.Value --output text 2>/dev/null | cut -d. -f1)
  echo "$r: AMI ${AMI[$i]}, security group $sg, G-instance vCPU quota ${QUOTA[$i]:-unknown}"
done

round=0
while true; do
  round=$((round + 1)); echo "== round $round  $(date +%H:%M:%S)"
  for t in $TYPES; do
    for i in "${!REGION_LIST[@]}"; do
      r=${REGION_LIST[$i]}; q=${QUOTA[$i]:-}
      if [[ "$q" =~ ^[0-9]+$ ]] && [ "$q" -gt 0 ] && [ "$(vcpu "$t")" -gt "$q" ]; then
        echo "  $t in $r: needs $(vcpu "$t") vCPU, quota is $q; skipped"; continue
      fi
      for s in ${SUBNETS[$i]}; do
        out=$(aws ec2 run-instances --region "$r" --image-id "${AMI[$i]}" --instance-type "$t" --key-name "wmta-$r" \
              --security-group-ids "${SG[$i]}" --subnet-id "$s" --instance-initiated-shutdown-behavior stop \
              --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3}" \
              --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
              --query 'Instances[0].InstanceId' --output text 2>&1)
        if [[ "$out" == i-* ]]; then
          echo "STARTED $t in $r ($s): $out"
          aws ec2 wait instance-running --instance-ids "$out" --region "$r"
          ip=$(aws ec2 describe-instances --instance-ids "$out" --region "$r" \
               --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
          echo "$out  $t  $r  $ip"
          echo "ssh -i ~/.ssh/wmta-$r.pem ubuntu@$ip"
          exit 0
        fi
        echo "  $t in $r ($s): $(echo "$out" | sed -n 's/.*An error occurred (\([^)]*\)).*/\1/p' | head -1)"
      done
    done
  done
  sleep 60
done
