"""Independent scalar enumeration of all allowed route paths; no builder imports."""


def enumerate_paths(hop_hub, hub_destination, excluded):
    """Return sorted (cost, original hop, hub) paths for each destination."""
    result = []
    for destination in range(8):
        paths = []
        for hop in range(8):
            for hub in range(8):
                if hub == excluded:
                    continue
                paths.append((1 + int(hop_hub[hop][hub])
                              + int(hub_destination[hub][destination]), hop, hub))
        result.append(sorted(paths))
    return result
