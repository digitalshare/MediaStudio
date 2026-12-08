"""Drive the GPU lab machine (stack ``mediastudio-gpu-lab``) through Systems Manager.

    python spikes/gpu-video/lab.py run 'nvidia-smi'          # run a shell command, print output
    python spikes/gpu-video/lab.py put local.png gpu-lab/in/  # copy a file to S3 for the machine
    python spikes/gpu-video/lab.py get gpu-lab/out/x.mp4 dir/ # copy a result back
    python spikes/gpu-video/lab.py launch [g6e.2xlarge,...]   # create the machine (retries zones)
    python spikes/gpu-video/lab.py up [g6e.2xlarge,...]       # start it as the first type with room
    python spikes/gpu-video/lab.py start | stop | status

The machine has no inbound access. Files travel through the artifacts bucket under gpu-lab/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import boto3

REGION = "us-east-1"
STACK = "mediastudio-gpu-lab"
BUCKET = "mediastudio-artifacts-572396339554-us-east-1"
SESSION = boto3.Session(profile_name="media", region_name=REGION)


# Best first. g6e: one L40S (48 GB) and 64 GB RAM. The others have 24 GB GPUs and 32 GB RAM.
TYPES = ["g6e.2xlarge", "g6.2xlarge", "g5.2xlarge"]


def instance_id() -> str:
    """The lab machine: the instance from the launch template that is not terminated."""
    r = SESSION.client("ec2").describe_instances(
        Filters=[
            {"Name": "tag:Name", "Values": ["mediastudio-gpu-lab"]},
            {
                "Name": "instance-state-name",
                "Values": ["pending", "running", "stopping", "stopped"],
            },
        ]
    )
    ids = [i["InstanceId"] for res in r["Reservations"] for i in res["Instances"]]
    if not ids:
        raise SystemExit("no lab machine: run `lab.py launch`")
    return ids[0]


def launch(types: list[str] = TYPES, rounds: int = 30, wait_s: int = 120) -> str:
    """Start one lab machine, trying every zone of the default VPC for each type, in rounds.

    GPU capacity in us-east-1 comes and goes by zone, and the account's GPU quota is only in
    us-east-1."""
    ec2 = SESSION.client("ec2")
    vpc = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"][0]
    subnets = ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc["VpcId"]]}])
    by_zone = {s["AvailabilityZone"]: s["SubnetId"] for s in subnets["Subnets"]}
    for n in range(rounds):
        for t in types:
            offered = ec2.describe_instance_type_offerings(
                LocationType="availability-zone",
                Filters=[{"Name": "instance-type", "Values": [t]}],
            )["InstanceTypeOfferings"]
            for zone in sorted(o["Location"] for o in offered):
                if zone not in by_zone:
                    continue
                try:
                    r = ec2.run_instances(
                        LaunchTemplate={"LaunchTemplateName": STACK},
                        InstanceType=t,
                        SubnetId=by_zone[zone],
                        MinCount=1,
                        MaxCount=1,
                    )
                except ec2.exceptions.ClientError as exc:
                    code = exc.response["Error"]["Code"]
                    print(f"round {n} {t} {zone}: {code}", flush=True)
                    if code not in ("InsufficientInstanceCapacity", "Unsupported"):
                        raise
                    continue
                iid = r["Instances"][0]["InstanceId"]
                print(f"launched {iid} {t} {zone}", flush=True)
                ec2.get_waiter("instance_status_ok").wait(InstanceIds=[iid])
                return iid
        time.sleep(wait_s)
    raise SystemExit("no GPU capacity")


def up(types: list[str] = TYPES, rounds: int = 60, wait_s: int = 60) -> str:
    """Start the stopped lab machine as the first type that has capacity in its zone (its disk
    stays in that zone). The type can only change while the machine is stopped."""
    ec2 = SESSION.client("ec2")
    iid = instance_id()
    for n in range(rounds):
        for t in types:
            cur = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
            if cur["State"]["Name"] == "running":
                return f"{iid} running as {cur['InstanceType']}"
            if cur["InstanceType"] != t:
                ec2.modify_instance_attribute(InstanceId=iid, InstanceType={"Value": t})
            try:
                ec2.start_instances(InstanceIds=[iid])
            except ec2.exceptions.ClientError as exc:
                if exc.response["Error"]["Code"] != "InsufficientInstanceCapacity":
                    raise
                print(f"round {n} {t}: no capacity", flush=True)
                continue
            ec2.get_waiter("instance_status_ok").wait(InstanceIds=[iid])
            return f"{iid} running as {t}"
        time.sleep(wait_s)
    raise SystemExit("no GPU capacity in the machine's zone")


def run(cmd: str, timeout_s: int = 3600, quiet: bool = False) -> tuple[int, str, str]:
    """Run ``cmd`` as root with bash on the machine; return (exit code, stdout, stderr).

    SSM keeps only the last 24 000 characters of each stream; send long output to a file."""
    ssm = SESSION.client("ssm")
    iid = instance_id()
    r = ssm.send_command(
        InstanceIds=[iid],
        DocumentName="AWS-RunShellScript",
        Parameters={
            "commands": ["#!/bin/bash", "export HOME=/root PATH=/root/.local/bin:$PATH", cmd],
            "executionTimeout": [str(timeout_s)],
        },
        TimeoutSeconds=60,
    )
    cid = r["Command"]["CommandId"]
    while True:
        time.sleep(3)
        try:
            inv = ssm.get_command_invocation(CommandId=cid, InstanceId=iid)
        except ssm.exceptions.InvocationDoesNotExist:
            continue
        if inv["Status"] not in ("Pending", "InProgress", "Delayed"):
            break
    out, err = inv["StandardOutputContent"], inv["StandardErrorContent"]
    if not quiet:
        sys.stdout.write(out)
        if err.strip():
            sys.stderr.write(err)
    return inv["ResponseCode"], out, err


def put(local: str, key: str) -> str:
    if key.endswith("/"):
        key += Path(local).name
    SESSION.client("s3").upload_file(local, BUCKET, key)
    return f"s3://{BUCKET}/{key}"


def get(key: str, local: str) -> Path:
    dest = Path(local)
    if local.endswith("/") or dest.is_dir():
        dest.mkdir(parents=True, exist_ok=True)
        dest = dest / Path(key).name
    SESSION.client("s3").download_file(BUCKET, key, str(dest))
    return dest


def power(action: str) -> str:
    ec2 = SESSION.client("ec2")
    iid = instance_id()
    if action == "start":
        ec2.start_instances(InstanceIds=[iid])
        ec2.get_waiter("instance_status_ok").wait(InstanceIds=[iid])
    elif action == "stop":
        ec2.stop_instances(InstanceIds=[iid])
    r = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]
    return f"{iid} {r['State']['Name']} {r['InstanceType']} {r['Placement']['AvailabilityZone']}"


if __name__ == "__main__":
    verb, *args = sys.argv[1:]
    if verb == "run":
        code, _, _ = run(args[0], int(args[1]) if len(args) > 1 else 3600)
        sys.exit(code)
    elif verb == "put":
        print(put(args[0], args[1]))
    elif verb == "get":
        print(get(args[0], args[1]))
    elif verb == "up":
        print(up(args[0].split(",") if args else TYPES))
    elif verb == "launch":
        print(launch(args[0].split(",") if args else TYPES))
    elif verb in ("start", "stop", "status"):
        print(power(verb))
    else:
        sys.exit(__doc__)
