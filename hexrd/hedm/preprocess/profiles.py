from dataclasses import dataclass, field, fields
import glob
import os
import yaml
from hexrd.hedm.preprocess.argument_classes_factory import (
    ArgumentClassesFactory,
    autoregister,
)
from hexrd.hedm.preprocess.yaml_internals import HexrdPPScriptArgumentsDumper
from typing import Any, Union, Optional, cast


class HexrdPPScript_Arguments(yaml.YAMLObject):
    """Base for detector profiles. Register subclasses with a CLI name and a YAML tag."""
    yaml_tag = "!HexrdPPScript_Arguments"
    profile_name = "none"
    yaml_loader = yaml.SafeLoader

    @classmethod
    def known_formats(cls) -> list[str]:
        """Get all know argument formats registered so far"""
        return ArgumentClassesFactory.get_registered()

    def dump_config(self) -> str:
        """Serialize this profile using its detector-specific YAML tag."""
        return yaml.dump(self, Dumper=HexrdPPScriptArgumentsDumper)

    @classmethod
    def create_default_config(cls, name: str) -> str:
        return cls.create_args(name).dump_config()

    @classmethod
    def create_args(cls, name: str, **kwargs: Any) -> 'HexrdPPScript_Arguments':
        """Construct a registered detector profile from field values."""
        return ArgumentClassesFactory.get_args(name)(**kwargs)

    @classmethod
    def load_from_config(cls, buffer: str) -> 'HexrdPPScript_Arguments':
        """Create an HexrdPPScript_Arguments instance from yaml string"""
        try:
            args = yaml.safe_load(buffer)
        except Exception as e:
            raise RuntimeError(f"Could not read config from buffer: {e}")
        return args

    def validate_arguments(self) -> None:
        pass


@dataclass
class Chess_Arguments(HexrdPPScript_Arguments):
    num_frames: int = 1440
    start_frame: int = 0
    threshold: int = 5
    ome_start: float = 0.0
    ome_end: float = 360.0
    style: str = "npz"
    output: str = "test"

    # CLI help and switches are inherited by new detector profiles.
    help_messages = {
        "base_dir": "raw data path on chess daq",
        "expt_name": "experiment name",
        "samp_name": "sample name",
        "scan_number": "ff scan number",
        "num_frames": "number of frames to read",
        "start_frame": "index of first data frame",
        "threshold": "threshold for frame caches",
        "ome_start": "start omega",
        "ome_end": "end omega",
        "style": "format for saving framecache",
        "output": "output filename",
    }

    short_switches = {
        "num_frames": "n",
        "start_frame": "s",
        "threshold": "t",
        "ome_start": "o",
        "ome_end": "e",
    }

    @property
    def ostep(self) -> float:
        return (self.ome_end - self.ome_start) / float(self.num_frames)

    def validate_arguments(self) -> None:
        super().validate_arguments()
        missing = [f.name for f in fields(self) if getattr(self, f.name) is None]
        if missing:
            raise RuntimeError(f"Required argument are missing a value: {missing}")


@dataclass
@autoregister
class Eiger_Arguments(Chess_Arguments):
    yaml_tag = "!Eiger_Arguments"
    profile_name = "eiger"
    absolute_path: Optional[str] = None
    eiger_stream_v2_threshold: str = 'threshold_1'
    eiger_stream_v2_multiplier: float = 1.0

    help_messages = {
        **Chess_Arguments.help_messages,
        "absolute_path": "absolute path to image file",
        "eiger_stream_v2_threshold": "Threshold to use for eiger-stream-v2 input file. Options are 'threshold_1', 'threshold_2', or 'man_diff', which is defined as `threshold_1 - multiplier * threshold_2`",
        "eiger_stream_v2_multiplier": "Multiplier to use for threshold setting 'man_diff'. Unused otherwise.",
    }

    short_switches = Chess_Arguments.short_switches.copy()

    def validate_arguments(self) -> None:
        super().validate_arguments()
        if not os.path.exists(self.file_name):
            raise RuntimeError(f'File {self.file_name} does not exist!')

    @property
    def file_name(self) -> str:
        return cast(str, self.absolute_path)


@dataclass
@autoregister
class Dexelas_Arguments(Chess_Arguments):
    yaml_tag = "!Dexelas_Arguments"
    profile_name = "dexelas"
    base_dir: Optional[str] = None
    expt_name: Optional[str] = None
    samp_name: Optional[str] = None
    scan_number: Optional[int] = None
    num_frames: int = 1441
    start_frame: int = 4  # usually 4 for normal CHESS stuff
    threshold: int = 50
    # !!!: hard coded options for each dexela for April 2017
    panel_opts: dict[str, list[list[Union[str, int]]]] = field(
        default_factory=lambda: {
            name: [["add-row", 1944], ["add-column", 1296], ["flip", direction]]
            for name, direction in (("FF1", "v"), ("FF2", "h"))
        }
    )

    help_messages = {
        **Chess_Arguments.help_messages,
        "panel_opts": "detector-specific options",
    }

    def validate_arguments(self) -> None:
        super().validate_arguments()
        if not all(os.path.exists(name) for name in self.file_names):
            raise RuntimeError("files don't exist!")

    @property
    def file_names(self) -> list[str]:
        # The required path components are checked before preprocessing.
        directory = os.path.join(cast(str, self.base_dir), cast(str, self.expt_name),
                                 cast(str, self.samp_name), str(self.scan_number), 'ff')
        return glob.glob(os.path.join(directory, '*.h5'))
