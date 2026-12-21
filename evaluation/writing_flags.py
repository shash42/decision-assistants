"""Parse the RL writing judge's binary flags."""

import json
import re


def parse_writing_json(text):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate writing flag")
        return result

    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.DOTALL | re.IGNORECASE)
    return json.loads(fenced[1] if fenced else text, object_pairs_hook=unique_keys)


def validate_writing_flags(flags, fields):
    if (not isinstance(flags, dict) or set(flags) != set(fields)
            or any(type(v) is not int or v not in (0, 1) for v in flags.values())):
        raise ValueError("Expected exactly the applicable writing flags as integer 0 or 1")
    return flags


def parse_writing_flags(text, fields):
    return validate_writing_flags(parse_writing_json(text), fields)
