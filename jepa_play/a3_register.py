"""Integer register semantics for the proposed A3 worlds.

This interpreter deliberately does not import the graph generator or its adjacency.
"""

LABELS = (
    "+1", "+2", "+3", "7-x", "3x+1", "5x+2",
    "swap01", "swap23", "swap45", "swap67", "left", "right",
)


def step(state: int, opcode: int) -> int:
    """Apply one Register-v0 operation to a three-bit state."""
    if type(state) is not int or state not in range(8):
        raise ValueError("state must be an integer in 0..7")
    if type(opcode) is not int or opcode not in range(12):
        raise ValueError("opcode must be an integer in 0..11")
    if opcode < 3:
        return (state + opcode + 1) % 8
    if opcode == 3:
        return 7 - state
    if opcode == 4:
        return (3 * state + 1) % 8
    if opcode == 5:
        return (5 * state + 2) % 8
    if opcode < 10:
        low = 2 * (opcode - 6)
        return state ^ 1 if state in (low, low + 1) else state
    if opcode == 10:
        return ((state << 1) & 7) | (state >> 2)
    return (state >> 1) | ((state & 1) << 2)


def run(state: int, program) -> int:
    """Apply instructions in order; an empty program leaves state unchanged."""
    if type(state) is not int or state not in range(8):
        raise ValueError("state must be an integer in 0..7")
    for opcode in program:
        state = step(state, opcode)
    return state
