"""Corruption benchmarks as TDA test streams.

Named `ctta_datasets` (not `datasets`) so it does not shadow tda/datasets, which TDA imports.
"""
from .corruptions import CORRUPTIONS, build_corruption_dataset
from .streams import build_stream, describe
from .loader import StreamInfo, build_stream_loader, check_stream
