"""Output checks shared by the child harness and trusted policy runner."""

import math
from ..domain import ContractError, ErrorCode, PlacementCandidate, integer_vector


def validate_output(role, value, max_candidates, candidate_count=0):
    def fail(code, message):
        raise ContractError(code, "output_schema", message, role)

    if not isinstance(value, list):
        fail(ErrorCode.OUTPUT_SCHEMA, "Return a list")
    if role == "generator":
        if len(value) > max_candidates:
            fail(ErrorCode.LENGTH, f"Candidate count exceeds {max_candidates}")
        for c in value:
            if (not isinstance(c, PlacementCandidate) or not integer_vector(c.position)
                    or not integer_vector(c.oriented_size, positive=True) or not isinstance(c.source, str)):
                fail(ErrorCode.OUTPUT_SCHEMA, "Candidates require tuple[int,int,int] position/positive size and str source")
    else:
        if len(value) != candidate_count:
            fail(ErrorCode.LENGTH, f"Expected {candidate_count} scores; got {len(value)}")
        for score in value:
            if type(score) not in (float, int):
                fail(ErrorCode.OUTPUT_SCHEMA, "Scores must be real numbers, excluding bool")
            try:
                finite = math.isfinite(score)
            except OverflowError:
                finite = False
            if not finite:
                fail(ErrorCode.NON_FINITE, "All scores must be finite")
    return value
