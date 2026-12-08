"""Finish the film with AWS Elemental MediaConvert: a loudness-normalised MP4 for download,
an HLS ladder for streaming, and poster frames, from the cut with sound in S3."""

from __future__ import annotations

import time

import boto3

REGION = "us-east-1"
ROLE_STACK = "mediastudio-mediaconvert"  # infra/mediaconvert-role.yaml
TARGET_LKFS = -16.0  # streaming loudness; broadcast would be -23 or -24
LADDER = [(1280, 720, 4_000_000), (960, 540, 2_200_000), (640, 360, 900_000)]


def h264(width: int, height: int, max_bitrate: int) -> dict:
    return {
        "Width": width,
        "Height": height,
        "ScalingBehavior": "DEFAULT",
        "Sharpness": 100,
        "CodecSettings": {
            "Codec": "H_264",
            "H264Settings": {
                "RateControlMode": "QVBR",
                "QvbrSettings": {"QvbrQualityLevel": 8},
                "MaxBitrate": max_bitrate,
                "CodecProfile": "HIGH",
                "CodecLevel": "AUTO",
                "EntropyEncoding": "CABAC",
                "GopSize": 2,
                "GopSizeUnits": "SECONDS",
                "NumberBFramesBetweenReferenceFrames": 3,
                "GopBReference": "ENABLED",
                "NumberReferenceFrames": 3,
                "DynamicSubGop": "ADAPTIVE",
                "AdaptiveQuantization": "AUTO",
                "QualityTuningLevel": "MULTI_PASS_HQ",
                "SceneChangeDetect": "TRANSITION_DETECTION",
            },
        },
    }


def aac(bitrate: int = 192_000) -> dict:
    return {
        "AudioSourceName": "Audio Selector 1",
        "AudioNormalizationSettings": {
            "Algorithm": "ITU_BS_1770_3",
            "AlgorithmControl": "CORRECT_AUDIO",
            "TargetLkfs": TARGET_LKFS,
            "PeakCalculation": "TRUE_PEAK",
            "TruePeakLimiterThreshold": -1.0,
        },
        "CodecSettings": {
            "Codec": "AAC",
            "AacSettings": {
                "Bitrate": bitrate,
                "CodingMode": "CODING_MODE_2_0",
                "SampleRate": 48000,
            },
        },
    }


def job_settings(source: str, dest: str) -> dict:
    """``source`` is the s3:// URI of the cut with sound; outputs go under ``dest`` (s3://.../)."""
    return {
        "TimecodeConfig": {"Source": "ZEROBASED"},
        "Inputs": [
            {
                "FileInput": source,
                "AudioSelectors": {"Audio Selector 1": {"DefaultSelection": "DEFAULT"}},
                "VideoSelector": {},
                "TimecodeSource": "ZEROBASED",
            }
        ],
        "OutputGroups": [
            {
                "Name": "File",
                "OutputGroupSettings": {
                    "Type": "FILE_GROUP_SETTINGS",
                    "FileGroupSettings": {"Destination": f"{dest}mp4/"},
                },
                "Outputs": [
                    {
                        "NameModifier": "_finished",
                        "ContainerSettings": {
                            "Container": "MP4",
                            "Mp4Settings": {"MoovPlacement": "PROGRESSIVE_DOWNLOAD"},
                        },
                        "VideoDescription": h264(*LADDER[0][:2], 6_000_000),
                        "AudioDescriptions": [aac()],
                    }
                ],
            },
            {
                "Name": "HLS",
                "OutputGroupSettings": {
                    "Type": "HLS_GROUP_SETTINGS",
                    "HlsGroupSettings": {
                        "Destination": f"{dest}hls/",
                        "SegmentLength": 6,
                        "MinSegmentLength": 0,
                        "SegmentControl": "SEGMENTED_FILES",
                        "ManifestDurationFormat": "INTEGER",
                        "OutputSelection": "MANIFESTS_AND_SEGMENTS",
                        "DirectoryStructure": "SINGLE_DIRECTORY",
                    },
                },
                "Outputs": [
                    {
                        "NameModifier": f"_{h}p",
                        "ContainerSettings": {"Container": "M3U8", "M3u8Settings": {}},
                        "VideoDescription": h264(w, h, rate),
                        "AudioDescriptions": [aac(128_000)],
                    }
                    for w, h, rate in LADDER
                ],
            },
            {
                "Name": "Posters",
                "OutputGroupSettings": {
                    "Type": "FILE_GROUP_SETTINGS",
                    "FileGroupSettings": {"Destination": f"{dest}posters/"},
                },
                "Outputs": [
                    {
                        "NameModifier": "_poster",
                        "ContainerSettings": {"Container": "RAW"},
                        "VideoDescription": {
                            "Width": 1280,
                            "Height": 720,
                            "CodecSettings": {
                                "Codec": "FRAME_CAPTURE",
                                "FrameCaptureSettings": {
                                    "FramerateNumerator": 1,
                                    "FramerateDenominator": 10,
                                    "MaxCaptures": 12,
                                    "Quality": 85,
                                },
                            },
                        },
                    }
                ],
            },
        ],
    }


class Finisher:
    def __init__(self, profile: str = "media"):
        session = boto3.Session(profile_name=profile, region_name=REGION)
        self.mc = session.client(
            "mediaconvert", endpoint_url=f"https://mediaconvert.{REGION}.amazonaws.com"
        )
        outputs = session.client("cloudformation").describe_stacks(StackName=ROLE_STACK)["Stacks"][
            0
        ]
        self.role = next(
            o["OutputValue"] for o in outputs["Outputs"] if o["OutputKey"] == "RoleArn"
        )

    def run(self, source: str, dest: str, poll: float = 10) -> dict:
        job = self.mc.create_job(
            Role=self.role,
            Settings=job_settings(source, dest),
            Tags={"project": "mediastudio"},
            StatusUpdateInterval="SECONDS_10",
        )["Job"]
        while job["Status"] in ("SUBMITTED", "PROGRESSING"):
            time.sleep(poll)
            job = self.mc.get_job(Id=job["Id"])["Job"]
        return job
