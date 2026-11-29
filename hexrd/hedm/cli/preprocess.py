"""Generate detector-specific preprocessing commands from the registered profiles."""

import argparse
from dataclasses import fields
import json
import logging
from types import UnionType
from typing import Any, get_args, get_origin, Union

from hexrd.hedm.preprocess.argument_classes_factory import ArgumentClassesFactory
from hexrd.hedm.preprocess.profiles import HexrdPPScript_Arguments

logger = logging.getLogger(__name__)


def configure_parser(sub_parsers: argparse._SubParsersAction) -> None:
    parser = sub_parsers.add_parser('preprocess', description='Preprocess detector images',
                                    help='Preprocess data from detector and attach metadata')
    profiles = parser.add_subparsers(dest='profile', required=True, help='Select detector profile')
    for name in HexrdPPScript_Arguments.known_formats():
        add_profile_subparser(profiles, name, HexrdPPScript_Arguments.create_args(name))
    parser.set_defaults(func=execute)


def execute(args: argparse.Namespace, _: argparse.ArgumentParser) -> None:
    from hexrd.hedm.preprocess.preprocessors import preprocess

    if args.generate_default_config:
        logger.info(HexrdPPScript_Arguments.create_default_config(args.profile))
        return
    if args.config is not None:
        profile = HexrdPPScript_Arguments.load_from_config(args.config.read())
    else:
        profile_type = ArgumentClassesFactory.get_args(args.profile)
        kwargs = {f.name: getattr(args, f.name) for f in fields(profile_type)}
        profile = HexrdPPScript_Arguments.create_args(args.profile, **kwargs)
    profile.validate_arguments()
    preprocess(profile)


def add_profile_subparser(
    subparsers: argparse._SubParsersAction, name: str, klass: HexrdPPScript_Arguments,
) -> None:
    """Use the profile's fields, defaults, help strings and short switches."""
    parser = subparsers.add_parser(
        name, help=f'Preprocess data for detector profile: {name}',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    for field in fields(klass):
        tp, default = _get_supported_type(field.type, getattr(klass, field.name))
        help_text = getattr(klass, 'help_messages')[field.name]
        if default is None:
            parser.add_argument(field.name, type=tp, help=help_text)
        else:
            switches = [f'--{field.name}']
            short = getattr(klass, 'short_switches').get(field.name)
            if short is not None:
                switches.insert(0, f'-{short}')
            parser.add_argument(*switches, type=tp, default=default, help=help_text)
    parser.add_argument('--generate-default-config', action='store_true',
                        help='Generate config file with default values')
    parser.add_argument('--config', type=argparse.FileType('r'), help='Read arguments from .pp config file')


def _get_supported_type(tp: Any, default_value: Any = None) -> tuple[Any, Any]:
    """Convert dict and optional fields to argparse converters and defaults."""
    if tp is dict or get_origin(tp) is dict:
        return json.loads, json.dumps(default_value)
    if is_optional(tp):
        return next(t for t in get_args(tp) if t is not type(None)), None
    return tp, default_value


def is_optional(field: Any) -> bool:
    return get_origin(field) in (Union, UnionType) and type(None) in get_args(field)
